#include "wiRenderer.h"
#include "wiHairParticle.h"
#include "wiEmittedParticle.h"
#include "wiSprite.h"
#include "wiScene.h"
#include "wiHelper.h"
#include "wiTextureHelper.h"
#include "wiEnums.h"
#include "wiBacklog.h"
#include "wiProfiler.h"
#include "wiOcean.h"
#include "wiGPUSortLib.h"
#include "wiGPUBVH.h"
#include "wiJobSystem.h"
#include "wiSpinLock.h"
#include "wiEventHandler.h"
#include "wiPlatform.h"
#include "wiSheenLUT.h"
#include "wiShaderCompiler.h"
#include "wiTimer.h"
#include "wiUnorderedMap.h" // leave it here for shader dump!
#include "wiFont.h"
#include "wiVoxelGrid.h"
#include "wiPathQuery.h"
#include "wiTrailRenderer.h"

#include "shaders/ShaderInterop_Postprocess.h"
#include "shaders/ShaderInterop_Raytracing.h"
#include "shaders/ShaderInterop_BVH.h"
#include "shaders/ShaderInterop_DDGI.h"
#include "shaders/ShaderInterop_VXGI.h"
#include "shaders/ShaderInterop_FSR2.h"
#include "shaders/uvsphere.hlsli"
#include "shaders/cone.hlsli"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_map> // GGMAX BR-0027: GG_GetCustomPSPipeline's node-based cache

using namespace wi::primitive;
using namespace wi::graphics;
using namespace wi::enums;
using namespace wi::scene;
using namespace wi::ecs;

namespace wi::terrain { extern int gg_triplanar_enable; extern std::atomic<uint64_t> gg_triplanar_draws, gg_triplanar_fallbacks; } // GGMAX 3.164
namespace wi::renderer
{

GraphicsDevice*& device = GetDevice();

Shader				shaders[SHADERTYPE_COUNT];
Texture				textures[TEXTYPE_COUNT];
InputLayout			inputLayouts[ILTYPE_COUNT];
RasterizerState		rasterizers[RSTYPE_COUNT];
DepthStencilState	depthStencils[DSSTYPE_COUNT];
BlendState			blendStates[BSTYPE_COUNT];
GPUBuffer			buffers[BUFFERTYPE_COUNT];
Sampler				samplers[SAMPLER_COUNT];

// GGMAX 1.67: triangles submitted to the main camera color pass (RENDERPASS_MAIN +
// DRAWSCENE_MAINCAMERA), accumulated across render jobs during the frame and latched
// once per frame in UpdatePerFrameData. Shadow/prepass/reflection passes excluded.
static std::atomic<uint64_t> gg_polycount_accum{ 0 };
static uint64_t gg_polycount_frame = 0;
uint64_t GG_GetMainCameraPolyCount()
{
	return gg_polycount_frame;
}

#if __has_include("wiShaderDump.h")
// In this case, wiShaderDump.h contains precompiled shader binary data
#include "wiShaderDump.h"
#define SHADERDUMP_ENABLED
size_t GetShaderDumpCount()
{
	return wiShaderDump::shaderdump.size();
}
#else
// In this case, shaders can only be loaded from file
size_t GetShaderDumpCount()
{
	return 0;
}
#endif // SHADERDUMP

#ifdef SHADERDUMP_ENABLED
// Note: when using Shader Dump, use relative directory, because the dump will contain relative names too
std::string SHADERPATH = "shaders/";
std::string SHADERSOURCEPATH = "../WickedEngine/shaders/";
#else
// Note: when NOT using Shader Dump, use absolute directory, to avoid the case when something (eg. file dialog) overrides working directory
std::string SHADERPATH = wi::helper::GetCurrentPath() + "/shaders/";
std::string SHADERSOURCEPATH = SHADER_INTEROP_PATH;
#endif // SHADERDUMP_ENABLED

// define this to use raytracing pipeline for raytraced reflections:
//	Currently the DX12 device could crash for unknown reasons with the global root signature export
//#define RTREFLECTION_WITH_RAYTRACING_PIPELINE

// Custom scene draw callbacks for game integration (shadow maps and env probes)
void (*customDraw_ShadowMap)(const wi::primitive::Frustum*, int, wi::graphics::CommandList) = nullptr;
void (*customDraw_EnvProbe)(const wi::primitive::Sphere*, const wi::primitive::Frustum*, uint32_t, wi::graphics::CommandList) = nullptr;

static thread_local wi::vector<GPUBarrier> barrier_stack;
void FlushBarriers(CommandList cmd)
{
	if (barrier_stack.empty())
		return;
	device->Barrier(barrier_stack.data(), (uint32_t)barrier_stack.size(), cmd);
	barrier_stack.clear();
}
void PushBarrier(const GPUBarrier& barrier)
{
	if (barrier.type == GPUBarrier::Type::BUFFER && barrier.buffer.state_before == barrier.buffer.state_after)
		return;
	if (barrier.type == GPUBarrier::Type::IMAGE && barrier.image.layout_before == barrier.image.layout_after)
		return;
	barrier_stack.push_back(barrier);
}

WIREFRAME_MODE wireframeMode = WIREFRAME_DISABLED;
bool wireRender = false;
bool debugBoneLines = false;
bool debugPartitionTree = false;
bool debugEmitters = false;
bool freezeCullingCamera = false;
bool debugEnvProbes = false;
bool debugForceFields = false;
bool debugCameras = false;
bool debugColliders = false;
bool debugSprings = false;
bool gridHelper = false;
bool advancedLightCulling = true;
bool variableRateShadingClassification = false;
bool variableRateShadingClassificationDebug = false;
float GameSpeed = 1;
bool debugLightCulling = false;
bool occlusionCulling = true;
// GGMAX delta 1.30: apparent-size object cull. Threshold = (world bounding radius / camera distance)
// cutoff, stored as fixed-point micro-units (tangent * 1e6) so it crosses the game/engine boundary as a
// plain uint32 atomic. 0 = disabled. Set per-frame by the game (MasterRenderer::Update) from the editor
// "Apparent Size" slider. Consumed in UpdateVisibility's object cull loop below: an object that passes the
// frustum but whose world AABB is too small for its distance (i.e. would render as a distant speck) is
// dropped from visibleObjects. Scale-invariant: the world AABB radius already bakes in original size x
// modified scale, and dividing by distance makes it a true on-screen apparent size.
std::atomic<uint32_t> gg_apparent_cull_bits{ 0 };

// GGMAX 1.37: hair/grass simulation static-skip (see UpdateRenderData).
//
// *** DISABLED BY DEFAULT 2026-07-25 (user decision after a full manual knob bisect) ***
// A 6-knob binary search over manual fresh-launch tests convicted THIS delta alone (Round E,
// 2/2) of an intermittent per-frame grass flicker during the level-load streaming window and
// after grass painting. Three layered fixes were attempted and shipped dormant here:
//   1.37b  ping-pong swap gated on sim frames (fixed real parity corruption — kept, correct)
//   1.37c  full-rate hysteresis (60-frame cooldown before the cadence may engage)
//   1.37d  frozen-velocity patch (vb_pre := vb_pos[0] on skipped frames so TAA sees zero
//          velocity while strands are static)
// 1.37b/c measurably reduced but did NOT eliminate the artifact; 1.37d (velocity-lie theory)
// did not eliminate it either — the residual mechanism is somewhere else in the skip/draw
// interaction and needs a frame-capture investigation (PIX/RenderDoc) to find. Until then the
// ~1.4ms GPU win (~73 -> ~78 FPS parked on TESTPRO1) is NOT worth the artifact.
// The runtime knob remains for future work: harness SET_HAIRSKIP <0|1> [windInterval].
bool gg_hair_sim_static_skip = false;
uint32_t gg_hair_sim_wind_interval = 4;
// GGMAX 1.50: GG grass wetmap opt-out (default OFF = grass stays permanently dry).
// Root cause of the "dark grass slowly brightens over 15-30s" editor/game artifact: the GG perf
// early-out in hairparticle_simulateCS skips all vertex writes for strands that are distance/
// frustum/LOD culled, so their entries in the ping-pong position buffer stay at the cleared raw
// zero = world (0,0,0), which on an island level is deep below the ocean. RefreshWetmaps (runs
// every frame while an ocean exists) reads those positions and pins such strands at wet~0.8 with
// drying disabled; hairparticlePS then renders wet strands with albedo lerped toward black, and
// they only dry (0.02-0.08/s = 15-30s) once drawn. DX11 grass never had wetmaps, so parity = dry.
// true restores stock Wicked wetting on grass for A/B: harness SET_GRASSWET <0|1>.
bool gg_grass_wetmap = false;
static XMFLOAT3 gg_hair_prev_eye = XMFLOAT3(0, 0, 0);
static XMFLOAT3 gg_hair_prev_at = XMFLOAT3(0, 0, 0);
static uint32_t gg_hair_parked_frames = 0;
// GGMAX 1.37c: full-rate hysteresis. Any forcing event (unsettled/new/regenerated/moved system,
// camera motion) holds genuine EVERY-FRAME simulation for this many frames before the cadence may
// engage. Without it, transition windows (grass streaming at load, painting) bounce the scheduler
// between full-rate and skipping — irregular sway hops + erratic motion vectors = residual flicker.
static uint32_t gg_hair_fullrate_cooldown = 0;
bool temporalAA = false;
bool temporalAADEBUG = false;
uint32_t raytraceBounceCount = 8;
bool raytraceDebugVisualizer = false;
bool raytracedShadows = false;
bool tessellationEnabled = true;
bool disableAlbedoMaps = false;
bool forceDiffuseLighting = false;
bool debugNormalVis = false;
bool SHADOWS_ENABLED = true;
bool SCREENSPACESHADOWS = false;
bool SURFELGI = false;
SURFEL_DEBUG SURFELGI_DEBUG = SURFEL_DEBUG_NONE;
bool DDGI_ENABLED = false;
bool DDGI_DEBUG_ENABLED = false;
uint32_t DDGI_RAYCOUNT = 256u;
float DDGI_BLEND_SPEED = 0.1f;
float GI_BOOST = 1.0f;
bool MESH_SHADER_ALLOWED = false;
bool MESHLET_OCCLUSION_CULLING = false;
// GGMAX 1.77: drop object-PSO permutations that GetObjectPSO can never select (see LoadShaders).
// Revert switch only — there is no reason to turn this off outside of a bisect.
bool gg_pso_trim = true;

// GGMAX 2.28: shadow-caster culling extrusion, in WORLD UNITS, used by CreateDirLightShadowCams.
//
// Stock Wicked extrudes the directional cascade's CULLING frustum along the light axis by
// `min(2000, farPlane) * 0.5` so that off-screen casters still shadow into view. That 2000 is a
// METRES-scale constant; GameGuru is INCHES (1 unit = 1 inch), so the allowance was 1000 units =
// **25 metres**, and any caster displaced further than that along the sun ray was culled — its
// shadow popping out of existence as it left view. In light-view space Z IS the light axis, and a
// caster shares X/Y with its own shadow, so this extrusion is the ONLY thing that can reject a
// caster whose shadow is still on screen.
// ★ The same metres-vs-inches rescale was already done for this function's INPUTS — see
// wickedcalls_part3.cpp:1460 on cascade_distances "whose stock default {8,80,800} is ~20 metres".
// This constant was missed.
// ⚠ Widening the cull is the sanctioned fix, not a hack: depth clip is off for shadows, so
// out-of-projection casters clamp correctly (see the stock comment at the use site).
// ⚠ COST: a wider cull selects more casters in the NEAR cascades, which are the most expensive.
// Raise it only with the shadow-pass ms and a hub sweep in hand. Set to 0 to restore stock.
// Harness: SET_SHADOWEXTRUDE <units>. See NIGHT_INVESTIGATIONS_2026-08-12.md section C.
float gg_shadow_caster_extrude = 4000.0f; // ~101 m; stock behaviour is 1000 u (25 m)

// GGMAX 1.79 (low-VRAM preset, batch 3): build object PSOs LAZILY.
// GGMAX 1.82: DEFAULT ON for everybody. Revert with setup.ini `lazypso=0`.
//
// After the 1.77 trim there are still ~7,500 object pipelines at ~96 KB of driver video memory
// each — roughly 720 MB — and a given level binds only a small fraction of them. Passing nullptr
// for renderpass_info puts them on the backend's deferred path: CreatePipelineState stores the
// stream, and pso_validate builds the real ID3D12PipelineState at first BIND, filling in the
// live pass's formats and sample count and caching it in pipelines_global keyed by
// {pso, renderpass_hash}. So only pipelines actually used ever reach the driver.
//
// This is a supported mode, not a trick — PSO_object_wire, hair, emitters and impostors already
// use the two-argument form. The cost is a first-use compile hitch per pipeline.
//
// Why it moved from the low-VRAM preset to the default path: Island Showdown binds 57 pipelines
// against 6337 built eagerly (~1%), for −633 MB with POLYS bit-identical and FPS flat-to-better.
// Behind `lowvram=1` that only reached users who hand-edit setup.ini, so the 8 GB majority paid
// ~700 MB for pipelines they never bind. The hitch is measured, not assumed — see the HITCH:
// line in GET_PERF_DATA (frame-time histogram + worst single frame) and pso_compile_max_ms in
// the DUMP_VRAM header, which is the number that matters: the WORST single compile, not the sum.
//
// ACCEPTANCE TEST for any change here: POLYS must stay bit-identical. A pipeline that fails to
// appear makes RenderMeshes skip the draw, so a missing PSO shows up immediately as fewer polys.
bool gg_pso_lazy_object = true;

// GGMAX 2.08: DX11 parity for DOUBLE-SIDED TRANSPARENT geometry — hair cards and leaves.
//
// The DX11 fork (WickedRepo, wiRenderer.cpp ~3736) carried a GGREDUCED-only rule with the
// comment "if mesh is double sided, probably hair or leaves, so ensure NO DEPTH WRITE happens
// to mess up coverage!". It did two things that upstream does not:
//   1. forced BLENDMODE_ALPHA -> BLENDMODE_ALPHANOZ, whose depth-stencil state is
//      DSSTYPE_DEPTHREAD — depth test on, depth WRITE OFF;
//   2. drew the back faces (cull FRONT) and then the FRONT faces only (cull BACK), rather than
//      back faces followed by both faces.
// Neither survived the DX12 port: upstream puts every transparent in DSSTYPE_TRANSPARENT, which
// writes depth (GGMAX 2.08 note: that is upstream commit c3e8d2df "transparent render pass allows
// equal depth test", not a fork regression).
//
// Why it eats hair: transparents are sorted back-to-front PER OBJECT, never per triangle. Inside
// one hair mesh the cards draw in index order, so a near card that happens to be drawn early
// writes depth across its whole footprint — including the soft feathered texels that carry alpha
// 0.2-0.9 and make hair read as hair — and every card behind it then fails the depth test and is
// never blended. The result is card-shaped bites taken out of the hair mass with the scalp
// showing through. Alpha test does not save it: it only rejects the fully transparent texels.
//
// Revert with setup.ini `hairnodepthwrite=0`.
bool gg_transparent_doublesided_nodepthwrite = true;

// GGMAX 2.09: DX11 parity for the FIRST-PERSON WEAPON — BLENDMODE_FORCEDEPTH.
//
// The DX11 fork gave `DisableObjectZDepth` objects (the gun, its secondary, the arms, HUD layers,
// importer collision shapes, the editor grid plane) userBlendMode = BLENDMODE_FORCEDEPTH, and
// RenderMeshes ran a second full pass over the batch list for exactly those materials:
//   pass A — back faces, DSSTYPE_WRITEONLY (depth write, compare ALWAYS), no blending;
//   pass B — front faces, BLENDMODE_ALPHA with the ordinary transparent depth state.
// Pass A stamps the weapon's own volume over the world's depth, so pass B cannot be clipped by
// whatever the player is standing against, while still self-occluding correctly.
//
// The DX12 port mapped FORCEDEPTH to BLENDMODE_OPAQUE (wickedcalls_part1.cpp) and kept only the
// SetDoubleSided(true), so the weapon became an ordinary opaque double-sided mesh that the world
// depth-tests against — measured live: pressing the player into a crate cut the front half off the
// pistol. Restored here on the (pso_backside, pso) pair that already exists for double-sided
// transparents, which is the same two draws in the same order.
//
// Revert with setup.ini `weaponforcedepth=0`, or live with the harness `SET_WEAPONDEPTH 0`.
bool gg_weapon_forcedepth = true;
// GGMAX 3.185: 1 = the weapon's front faces draw before its back-face fill. They write depth, so the fill (depth-tested) is then shaded only
// where no front face is (barrel bores, open cuffs) instead of under the whole weapon. 0 = fill first (until 3.184). 2 = no fill (timing only).
int gg_weapon_front_first = 1;

// GGMAX 2.14: the SECOND half of the DX11 weapon look — SHADERTYPE_WEAPON / WEAPON_SHADOW.
// DX11 pulled the shading position to 1/3 camera distance inside DirectionalLight/PointLight/
// SpotLight so a gun clipping into a wall is not shadowed BY that wall. 2.09 restored the depth
// carve; without this the gun still goes dark when the player presses against geometry.
// DX11 tagged the set on the same line as FORCEDEPTH (wickedcalls.cpp:3336-3337), so the existing
// GG_FORCEDEPTH material flag is the faithful selector — see wiScene_Components.cpp.
// Revert with setup.ini `weaponshadow=0`, or live with the harness `SET_WEAPONSHADOW 0`.
bool gg_weapon_shadow = true;

// GGMAX BR-0061: DX11 parity for the Lua SetWeaponArmsVisible(1,...) — the game mirrors its bHideWeapons
// here. DX11 RenderMeshes skipped every SHADERTYPE_WEAPON subset while it was set (DX11 wiRenderer.cpp
// ~3682), in every pass. Vehicle scripts (spacecraft.lua, aircraft.lua) use it to keep the weapon firing
// while the first-person weapon/arms are not drawn.
// GGMAX BR-0061b: the set is the GG_WEAPONSHADER material bit (== DX11 shaderType WEAPON), NOT GG_FORCEDEPTH.
// SetMeshDisableDepth(true) sets it for any weaponforcedepth; only the game's DX11-mirrored shaderType writers
// clear it, never SetMeshTransparent or depth re-enable. So prompt3d/PromptLocal planes, HUD layers, VR hands
// and zdepth=2 entities hide too, as on DX11. weaponforcedepth=0 no longer changes what is hidden.
bool gg_hide_weapons = false;
// GGMAX BR-0061b: subsets skipped by gg_hide_weapons, cumulative (harness SET_WEAPONDEPTH readout). Only
// touched while hiding. Proves non-carve members (prompts, zdepth=2 entities) are skipped.
std::atomic<uint64_t> gg_dbg_hideweapon_skips{ 0 };

// GGMAX 2.10: punctual lights use the DX11 product falloff (OPTION_BIT_GG_DX11_LIGHT_FALLOFF).
// The DX11 product shaded every point/spot light as energy * (1 - d2/r2)^2 — no inverse-square
// term — with a constant energy of 30 set once at light creation (DX11 wickedcalls.cpp:6655);
// range alone shaped the curve. The DX12 port kept upstream's windowed 1/d2 attenuation and
// tried to bridge the difference with a range²×π/4 intensity heuristic (tuned while the 2.07g
// fp16 overflow had deleted the attenuation window), which can never reproduce the DX11 SHAPE:
// mid-range flood reads roughly half as bright and collapses into a hot pool at the source.
// With this bit on, lightingHF swaps in the DX11 curve and the game passes intensity in DX11
// energy units (30) — a 1:1 unit match since both engines carry exactly one Lambert 1/PI on
// diffuse and both specular D terms their own. Revert with setup.ini `lightfalloff=0`, or live
// with the harness `SET_LIGHTFALLOFF 0` for a same-session A/B.
bool gg_dx11_light_falloff = true;
// GGMAX BR-0041: see wiRenderer.h. Rides the existing tonemap flags word (no new push-constant data).
bool gg_tonemap_gamma22 = true;
// GGMAX 3.114: OPTION_BIT_GG_DX11_FOG_CURVE (fogHF.hlsli GetFogAmount). The default fog start of a
// GameGuru level is 40000 (visuals_resetvalues), so this changes the distant haze on most levels.
bool gg_dx11_fog_curve = true;
// GGMAX 2026-12-09: true (default) = a wide spot's tile culling sphere is the smaller of the cone sphere and the range sphere
// (lightCullingCS); false = the stock cone sphere, which past a 45 deg half-angle is bigger than the range sphere (A/B only,
// harness SET_SPOTCULL). Rides OPTION_BIT_GG_SPOT_CULL_STOCK.
bool gg_spot_cull_tight = true;
// GGMAX 3.126: MiniEngine's MSAO tolerances are absolute in depth NORMALISED BY zFar (upsample: |dz|/zFar
// against 1e-7 and a 1e-3 noise filter; blur: zFar/z deltas against a pixel-sized StepSize), tuned for a
// ~100 m far plane. GameGuru levels run zFar = 500000 inches (12.7 km), so a railing 1-2 m in front of a
// wall falls inside the noise tolerance: unmatched railing pixels took ~98% of the wall's AO and the blur
// smeared across the thin posts - dark patches that swim as the posts change pixel column (DX11 the same).
// MiniEngine's design point is ~100 m (4000 inches): on that railing AO-buffer dark coverage 91% -> 54% (editor), 74% ->
// 46% (Test Level), flat-surface flicker over sub-pixel yaw 22% -> 6% of pixels. But the tighter noise filter lightens every
// other pixel row of contact AO on grazing ground (only even rows have an exact half-res twin), from ~20 m out at 4000.
// Swept 4000/10000/20000 with the 3.126b depth pick: 10000 (254 m) kept the railing at 57% dark (stock 90%), gave the
// least pop-in, and half the extra row striping of 4000 (far-ground index stock 6.30, 4000 7.11, 10000 6.71).
float gg_msao_reference_far = 10000.0f;
// GGMAX 3.126b: see MSAO_PREPARE (ShaderInterop_Postprocess.h)
uint32_t gg_msao_downsample_mode = 1;
float gg_msao_downsample_edge = 0.1f;
// GGMAX 3.129: the forward light mask (env probe captures, voxelize) must name slots of frameCB.lights. That array
// is written in TYPE GROUPS (directional, spot, point, rect; inactive lights skipped) while vis.visibleLights is in
// another order (since BR-0006 nearest-first, trimmed to what the entity array takes; before that scene order and not
// even stable past 63 lights - per-group stream compaction appends groups in completion order). Stock ForwardEntityCullingCPU set bit i for visibleLights[i] and the shader loaded slot i, so
// a capture lit each object with whatever light happened to sit at that slot. UpdatePerFrameData records the scene
// light written to each of the first 64 slots; the mask is built from that table.
bool gg_forward_lightmask_slots = true;
bool gg_forward_lightmask_audit = false;
static constexpr uint32_t GG_FWD_LIGHT_SLOTS = 64; // = xForwardLightMask's two 32-bit buckets
static uint32_t gg_fwd_slot_light[GG_FWD_LIGHT_SLOTS] = {};
static uint32_t gg_fwd_slot_count = 0;     // slots written this frame (may exceed 64)
static const wi::scene::Scene* gg_fwd_slot_scene = nullptr; // the scene those light indices belong to
static std::atomic<uint64_t> gg_fwd_audit[2][5] = {};
void GG_GetForwardLightMaskAudit(GG_ForwardLightMaskAudit out[2], bool reset)
{
	for (int p = 0; p < 2; ++p)
	{
		uint64_t v[5];
		for (int k = 0; k < 5; ++k)
			v[k] = reset ? gg_fwd_audit[p][k].exchange(0) : gg_fwd_audit[p][k].load();
		out[p].batches = v[0]; out[p].bits = v[1]; out[p].wrong = v[2]; out[p].missed = v[3]; out[p].overcap = v[4];
	}
}
uint32_t GG_GetForwardLightSlots(uint32_t* outLightIndices, uint32_t maxCount)
{
	const uint32_t n = std::min(std::min(gg_fwd_slot_count, GG_FWD_LIGHT_SLOTS), maxCount);
	for (uint32_t i = 0; i < n; ++i)
		outLightIndices[i] = gg_fwd_slot_light[i];
	return gg_fwd_slot_count;
}
std::atomic<size_t> SHADER_ERRORS{ 0 };
std::atomic<size_t> SHADER_MISSING{ 0 };
bool VXGI_ENABLED = false;
bool VXGI_REFLECTIONS_ENABLED = true;
bool VXGI_DEBUG = false;
int VXGI_DEBUG_CLIPMAP = 0;
bool CAPSULE_SHADOW_ENABLED = false;
float CAPSULE_SHADOW_ANGLE = XM_PIDIV4;
float CAPSULE_SHADOW_FADE = 0.2f;
bool SHADOW_LOD_OVERRIDE = true;
// ★★★ GGMAX 3.31: Super Quick Objects. 1 = every expensive material permutation is drawn with
// the base PBR shader instead, and tessellation is skipped. See the long note at the variant
// selection in RenderMeshes.
int gg_super_quick_objects = 0;
bool gg_skip_output_clears = true; // GGMAX 3.185: blur, FXAA, tonemap, downsample and underwater write every texel of their output - no clear first

Texture shadowMapAtlas;
Texture shadowMapAtlas_Transparent;
// GGMAX 3.66: one-shot permission for the shadow atlas to get SMALLER. See GG_ArmShadowAtlasShrink.
// GGMAX 3.69: and the condition must HOLD for a run of frames before the arm is spent, so the
// shrink lands on the settled level rather than on the one-light load transient.
static bool gg_shadowAtlasShrinkArmed = false;
static int gg_shadowAtlasShrinkStreak = 0;            // GGMAX 3.69: consecutive qualifying frames
static constexpr int GG_SHADOW_SHRINK_SETTLE = 90;    // ~1.5 s at 60 fps
static int gg_shadowAtlasShrinkReports = 0; // GGMAX 3.66 DIAG

// GGMAX 3.66 DIAG (temporary - remove with the two GGATLAS call sites). Append+flush to
// gg_atlas.txt beside the EXE. NOT wi::backlog: that only writes its file from its destructor,
// which a harness taskkill never reaches, so the first attempt at this trace produced an empty
// log and looked exactly like instrumentation that had not run.
static void gg_atlas_trace(const char* msg)
{
	// OPT-IN, same convention as dred.txt / leakterraintex.txt: does nothing unless a file named
	// gg_atlas_trace.txt sits beside the EXE. The shadow-atlas investigation is UNFINISHED (the
	// packer asks for 12288x4096 for a level that asks for 5120x1024 when loaded cold, stable
	// across the whole settle), so this stays in the tree ready to arm rather than being deleted
	// and rewritten from scratch next time.
	static const bool armed =
		wi::helper::FileExists(wi::helper::GetDirectoryFromPath(wi::helper::GetExecutablePath()) + "gg_atlas_trace.txt");
	if (!armed) return;
	FILE* f = fopen(wi::helper::GetDiagnosticPath("gg_atlas.txt").c_str(), "a");
	if (f == nullptr) return;
	fprintf(f, "%s\n", msg);
	fflush(f);
	fclose(f);
}

// GGMAX: does ANYTHING actually render into the transparent shadow atlas? The atlas is an
// RGBA16F render target sized with the shadow packer — measured at 512 MB on four hub demos,
// 772 MB including its depth partner on Bounty, a level with no grass at all. Halving it to
// RGBA8 is only safe if the alpha channel's depth value is unused, because
// TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK compares `transparent_shadow.a > cmp`.
// So count the batches that reach the transparent shadow queue rather than assume. Reported on
// the harness SHADOWT line; a level that never populates it can drop the format for free.
std::atomic<unsigned long long> gg_dbg_transparent_shadow_batches{ 0 };

// GGMAX 2.28: how many objects the DIRECTIONAL cascade cull actually selected as shadow casters,
// for the frame just gathered. This is the EXECUTED-CHECK for gg_shadow_caster_extrude: the
// extrusion is invisible to VISIBLE_OBJECTS (it culls casters, not camera visibility), so without
// this counter an A/B on the knob cannot tell "no cost" from "the knob did nothing".
// ⚠ That exact failure already happened once tonight on the decal pool (SWITCHESCAPE_PERF §24.2):
// every timing number looked healthy while the mechanism under test never ran.
// Reset each gather so the value is per-frame, not cumulative.
std::atomic<unsigned int> gg_dbg_shadow_casters{ 0 };
// GGMAX 3.108: SHADOW_DISTANCE_FADE objects (the tree pool) dissolve their sun shadow with their
// distance fade. gg_shadow_distance_fade = false restores the stock hard cut (harness
// SET_SHADOWDISTFADE 0, for A/B); gg_dbg_shadow_fading counts the casters inside their fade band this
// frame - the executed-check that the dither is actually being asked for.
bool gg_shadow_distance_fade = true;
std::atomic<unsigned int> gg_dbg_shadow_fading{ 0 };
std::atomic<unsigned long long> gg_dbg_transparent_shadow_frames{ 0 };

// GGMAX: skip the transparent shadow DRAWS (harness SET_TRANSPARENTSHADOWS 0). The atlas is
// cleared to (1,1,1,0) — rgb white so the tint multiply is a no-op, alpha 0 so the secondary
// depth check `transparent_shadow.a > cmp` always fails — so skipping the draws is exactly
// "feature off" with no other change. This exists to answer whether the 512 MB atlas buys
// anything VISIBLE, since the measured batch counts prove it is written on every hub level and
// therefore cannot simply be narrowed to RGBA8 (8-bit alpha would quantise that depth compare).
// GGMAX 1.78 — DROPPED BY PRODUCT DECISION (2026-08-02). The measured answer to the question
// above is that the atlas buys nothing visible in MAX, and it is pure floor cost: 160 MB on
// every level and 512 MB on Amazon / Foggy Forest / Disruption / Bounty. Default is now false,
// the atlas is NOT ALLOCATED at all, and it is dropped from the shadow render pass.
//
// Turning it off is safe by construction rather than by luck: when the atlas is invalid,
// UpdateRenderData binds `texturehelper::getWhite()` (1,1,1,1) in its place, and every shader
// site does `pcf *= transparent_shadow.rgb` — a multiply by white, i.e. a no-op — whether or not
// TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK takes the branch. The 1x1 sample that remains is
// negligible; removing it entirely would mean defining DISABLE_TRANSPARENT_SHADOWMAP and
// recompiling the shader set, which is not worth the churn.
//
// Kept as a lever (harness SET_TRANSPARENTSHADOWS 1) so the decision can be re-examined, but note
// re-enabling only restores the DRAWS — the atlas is allocated on the next shadow-packer resize.
bool gg_transparent_shadows = false;

int max_shadow_resolution_2D = 1024;
int max_shadow_resolution_cube = 256;
// GGMAX 2.07: spot/rect lights size from their own knob. Before this they rode
// max_shadow_resolution_2D, which the game feeds the SUN CASCADE resolution — the editor's
// "Spot Lights" resolution dropdown was dead.
int max_shadow_resolution_spot = 1024;

// GG Phase 1 (local shadow budget): cap the number of local shadow casters that receive an
// atlas slot per frame, reviving the DX11 iShadowSpotMax/iShadowPointMax behaviour the atlas
// rewrite dropped. -1 = uncapped (stock engine, byte-identical); 0 = that type's shadows off.
// GGMAX 2.07: SPLIT PER TYPE. The single budget was fed from iShadowPointMax alone yet gated
// point AND spot/rect together, so the editor's spot count dropdown did nothing and the point
// count dropdown controlled spot shadows (user-proven on the TESTPRO2 1-spot/1-point scene).
static int localShadowBudgetSpot = -1;  // SPOT + RECTANGLE casters
static int localShadowBudgetPoint = -1; // POINT casters
static bool GG_LocalShadowBudgetActive() { return localShadowBudgetSpot >= 0 || localShadowBudgetPoint >= 0; }
static int localShadowGrantedCount = 0;   // local casters granted a shadow slot this frame

// GGMAX 2.06: shadow-pack diagnostics (pose-dependent spot-shadow flicker hunt) — the
// final pack scale and each packed light's rect, readable via GG_GetShadowRects below.
float gg_dbg_shadow_pack_scale = 1.0f;
struct GGShadowRectDbg { uint32_t entity; int w; int h; int type; int slices; };
GGShadowRectDbg gg_dbg_shadow_rects[64];
uint32_t gg_dbg_shadow_rect_count = 0;
uint32_t GG_GetShadowRects(uint32_t* entities, int* widths, int* heights, int* types, uint32_t maxn, float* scale, int* slices)
{
	if (scale) *scale = gg_dbg_shadow_pack_scale;
	uint32_t n = std::min(gg_dbg_shadow_rect_count, maxn);
	for (uint32_t i = 0; i < n; ++i)
	{
		entities[i] = gg_dbg_shadow_rects[i].entity;
		widths[i] = gg_dbg_shadow_rects[i].w;
		heights[i] = gg_dbg_shadow_rects[i].h;
		types[i] = gg_dbg_shadow_rects[i].type;
		if (slices) slices[i] = gg_dbg_shadow_rects[i].slices;
	}
	return n;
}
static int localShadowCappedCount = 0;    // local casters denied a slot (rendered fully lit)
static int localShadowRenderedCount = 0;  // local shadows actually re-rendered this frame
// GGMAX BR-0006: full local-atlas clears since startup. The per-frame counters above only show the frame a harness read
// lands on, so a once-per-camera-move full re-render was invisible to them.
static uint32_t gg_localShadowFullClearTotal = 0;
static wi::vector<wi::ecs::Entity> localShadowGrantedPrev; // last frame's granted set (Phase 1.5 hysteresis)
// GGMAX 3.30: entities whose cached local shadow must refresh THIS frame because a shadow caster
// moved inside their range. Empty = every cached shadow is reusable. Rebuilt every frame by the
// Phase 2 decision and consumed by DrawShadowmaps. Keyed by ENTITY, never by the per-frame light
// index, which is reused.
static wi::vector<wi::ecs::Entity> localShadowDirty;
// ⚠ Both the per-rect CLEAR pass and the render loop call this. They must never disagree: a
// rect re-rendered without being cleared blends into last frame's depth, and a rect cleared
// without being re-rendered renders fully lit.
static bool gg_IsLocalShadowDirty(wi::ecs::Entity e)
{
	for (size_t i = 0; i < localShadowDirty.size(); ++i)
		if (localShadowDirty[i] == e) return true;
	return false;
}
// GGMAX BR-0034: lights made dirty THIS frame only by a moving caster near them. They may keep the cheap main-camera face
// cull and occlusion predication (they are likely to re-render next frame anyway), are remembered as INCOMPLETE, and get
// one complete render on the first frame nothing moves near them. Every other re-render fills all faces.
static wi::vector<wi::ecs::Entity> localShadowPartialOk;
static wi::vector<wi::ecs::Entity> localShadowIncomplete;
static bool gg_IsLocalShadowPartialOk(wi::ecs::Entity e)
{
	for (size_t i = 0; i < localShadowPartialOk.size(); ++i)
		if (localShadowPartialOk[i] == e) return true;
	return false;
}
// Master switch, so the all-or-nothing behaviour can be restored in one command if a level ever
// shows stale shadows. 0 = stock 2.07d behaviour (any moved caster re-renders everything).
int gg_shadow_perlight_invalidate = 1;
// ★★★ Frames between forced round-robin refreshes of one cached slot. 0 disables the floor.
//
// The moved-caster detector has never been complete - the comment at the decision already admits
// bone-only animation is invisible to it, and it relied on "masked in practice by rect churn"
// which 3.29 then removed. Rather than keep extending the detector one user repro at a time,
// bound the damage: every slot refreshes on a rotation whether or not anything marked it.
int gg_shadow_refresh_floor = 4;
static uint32_t localShadowRefreshCursor = 0;
// Phase 2 static-cache: when the granted local-shadow layout is unchanged, LOAD (persist) the shadow
// atlas and skip re-rendering the cached local shadows. Any structural change forces one full-render
// frame that repopulates the cache. All-or-nothing: a static torch bank converges to 0 re-renders/frame.
static bool localShadowCachingEnabled = false;      // master switch (game enables it when the cap is active)
static bool localAtlasFullClear = true;             // this frame: whole atlas clears + all locals re-render
// GGMAX 3.29: number of discrete steps the per-light shadow resolution may take. 0 = stock
// continuous sizing, which makes the atlas layout change on EVERY frame the camera translates and
// therefore re-renders every cached local shadow. See gg_QuantiseShadowAmount below.
int gg_shadow_res_steps = 4;
// GGMAX 3.89: Water Reflection Size. 0 = stock internal-resolution/4 for the planar
// reflection target. See wiRenderer.h and the only consumer, setReflectionsEnabled.
int gg_reflection_width = 0;
// GGMAX 3.90: Water Reflection Blur - passes of the separable Gaussian over the resolved
// planar reflection. 0 = off. See wiRenderer.h and the consumer in wiRenderPath3D.cpp.
int gg_reflection_blur = 0;
static bool localShadowInvalidate = true;           // settings/level change -> next decision forces a full clear
static uint64_t localShadowDecisionFrame = ~0ull;   // frame the Phase 2 decision was produced
// GGMAX 2.07c: dir + cone are part of the key — the spot shadow's content depends on the
// light's DIRECTION and CONE ANGLE too. Without them, editing Spotlight Radius (or rotating
// a spot in place) changed the projection while the cache kept serving the map rendered with
// the old cone: shadows landed where they shouldn't until any move re-keyed the position.
struct LocalShadowSlot { wi::ecs::Entity ent = wi::ecs::INVALID_ENTITY; int rx = 0, ry = 0, rw = 0, rh = 0; XMFLOAT3 pos = {}; float range = 0; XMFLOAT3 dir = {}; float cone = 0; XMFLOAT4 rot = {}; float length = 0, height = 0; int type = -1; bool ds = false; int bias = -1; }; // BR-0034: rot/size/type too; 2026-12-08: ds = double-sided shadow flag; 2026-12-09: bias = per-light Spotlight Bias level
static wi::vector<LocalShadowSlot> localShadowCache; // last-rendered granted layout (sorted by Entity)
static uint32_t localShadowCacheAtlasW = 0, localShadowCacheAtlasH = 0;
// ★★★ GGMAX BR-0034: PER-LIGHT layout invalidation + STICKY atlas places.
//
// Until now any difference anywhere in the granted local layout (one light entering or leaving the view frustum, one
// rect changing size, the packer shifting every rect after it because a new light sorted in front) re-rendered EVERY
// local shadow and the sun. (Measured on a TESTPRO2 walk: ~30 such full clears in ~29,000 frames, each re-rendering
// every granted lamp - hitch frames, NOT the average-FPS cost; average FPS did not change. Riley's station slowdown - 38
// -> 60 FPS with ALL shadows off, 44 -> 71 for Lee with point shadows off - was not measured with this change and is
// not explained by it; the part-A visibility work is still open.)
// Two parts: (1) a light whose own slot (rect + pose) equals last frame's keeps its texels and only lights whose slot
// changed re-render; (2) the packed layout keeps every rect that did not change size at LAST frame's place and drops only
// new/resized rects into free space, so one light entering the view no longer moves everyone else.
// ⚠ A cached shadow must hold ALL of its faces: the per-face main-camera cull and the occlusion predication used to leave
// unseen faces cleared-but-unrendered, which only looked right because every frame re-rendered. While caching is on they
// are bypassed (see gg_LocalShadowCacheFillsAllFaces).
// 0 = the old all-or-nothing behaviour for both parts (harness SET_SHADOW_PERLIGHT_LAYOUT).
int gg_shadow_perlight_layout = 1;
static uint64_t localShadowDrawnDecision = ~0ull;   // last decision frame DrawShadowmaps actually consumed
static uint32_t gg_localShadowStickyKept = 0;        // rects that kept their place this frame (instrument)
static uint32_t gg_localShadowStickyFailTotal = 0;   // sticky placement fell back to the plain pack (instrument)
static uint32_t gg_localShadowRenderedTotal = 0;     // local shadow re-renders since startup (instrument)
// ★★★ GGMAX BR-0034 part A: VISIBLE-RECEIVER FEEDBACK. The main view's tiled light culling sets one bit per entity-array
// slot for every spot/point/rect light that reaches visible opaque depth in some tile (lightCullingCS u1). The bits come
// back to the CPU GetBufferCount() frames later. A cached light that has not been seen for gg_shadow_unseen_frames
// feedback frames is UNSEEN: its caster-dirty / object-count re-renders are skipped and the cached texels are kept (the
// refresh floor passes over it; a map left incomplete by a culled render still gets its completing render, so nothing
// blank is ever parked). Skipped lights are remembered STALE and get one complete render as soon as the feedback sees
// them again (a couple of frames late; at most 4 per frame). Layout changes (new rect / pose) still render.
// Shading needs no skip: the tiled lists already leave an unseen light out of every pixel's loop.
// Volumetric lamps are never skipped. A frame without usable feedback (sentinel missing, gap) treats every light as seen
// and reveals nobody. Known limits: only the main view feeds back (a lamp seen only in a water reflection, a
// render-to-texture camera, an env probe capture or the voxelizer keeps a stale shadow until the main view sees it);
// transparent-only receivers do not count as seen.
// 0 = off (harness SET_SHADOW_UNSEEN_SKIP). Active only while the per-light cache is (gg_shadow_perlight_layout).
int gg_shadow_unseen_skip = 1;
int gg_shadow_unseen_frames = 8;
static GPUBuffer ggLightSeenBuffer;                   // main view: UAV bits
static GPUBuffer ggLightSeenScratch;                  // other views bind this (writes discarded)
static GPUBuffer ggLightSeenReadback[GraphicsDevice::GetBufferCount()];
struct GGLightSeenSnap
{
	uint64_t frame = ~0ull;                           // frame whose entity array this is
	bool dispatched = false;                          // the main culling wrote + copied the bits that frame
	const wi::scene::Scene* scene = nullptr;
	wi::ecs::Entity ent[SHADER_ENTITY_COUNT];         // entity-array slot -> light entity (INVALID = not a local light)
};
static GGLightSeenSnap ggLightSeenSnap[GraphicsDevice::GetBufferCount()];
static wi::unordered_map<wi::ecs::Entity, uint64_t> ggLightLastSeen; // light -> last feedback frame it was seen
static wi::vector<wi::ecs::Entity> ggLightTested;    // lights the latest used feedback tested (sorted)
static uint64_t ggLightSeenFeedbackFrame = ~0ull;     // frame of the latest feedback used
// GGMAX 2026-12-09: the latest tile light stats the DEBUG culling variant wrote after the seen bits (GetTileLightStats).
static std::mutex ggTileStatsLock;
static uint32_t ggTileStats[GG_TILESTAT_COUNT] = {};
static wi::vector<std::pair<wi::ecs::Entity, uint32_t>> ggTileStatsPerLight; // local light -> OPAQUE tiles it is listed in
static uint64_t ggTileStatsFrame = ~0ull;             // frame those stats were culled on
static wi::vector<wi::ecs::Entity> ggUnseenStale;    // re-renders skipped while unseen -> render when seen
static uint32_t gg_unseenSkippedTotal = 0;           // instrument: re-renders skipped (since startup)
static uint32_t gg_unseenRevealTotal = 0;            // instrument: catch-up renders on being seen again
static uint32_t gg_unseenNow = 0;                    // instrument: granted cached lights unseen at the last decision
static bool gg_IsLightUnseen(wi::ecs::Entity e)
{
	if (gg_shadow_unseen_skip == 0 || gg_shadow_perlight_invalidate == 0 || ggLightSeenFeedbackFrame == ~0ull)
		return false;
	if (!std::binary_search(ggLightTested.begin(), ggLightTested.end(), e))
		return false; // the feedback did not test it (no slot / past the entity cap) -> treat as seen
	auto it = ggLightLastSeen.find(e);
	if (it == ggLightLastSeen.end())
		return false;
	return ggLightSeenFeedbackFrame - it->second >= (uint64_t)std::max(1, gg_shadow_unseen_frames);
}
static void gg_MarkUnseenStale(wi::ecs::Entity e)
{
	// count one skipped re-render per light per frame (several movers near one light are still one render)
	static uint64_t ggSkipFrame = ~0ull;
	static wi::vector<wi::ecs::Entity> ggSkipThisFrame;
	const uint64_t f = wi::graphics::GetDevice() != nullptr ? wi::graphics::GetDevice()->GetFrameCount() : 0;
	if (f != ggSkipFrame) { ggSkipFrame = f; ggSkipThisFrame.clear(); }
	if (std::find(ggSkipThisFrame.begin(), ggSkipThisFrame.end(), e) == ggSkipThisFrame.end())
	{
		ggSkipThisFrame.push_back(e);
		gg_unseenSkippedTotal++;
	}
	for (wi::ecs::Entity s : ggUnseenStale)
		if (s == e) return;
	ggUnseenStale.push_back(e);
}
struct GGStickyRect { uint64_t key; int x, y, w, h; };
static wi::vector<GGStickyRect> gg_stickyPrev;       // last frame's packed layout (packer rects, slice multiples kept)
static bool gg_LocalShadowCacheFillsAllFaces()
{
	return localShadowCachingEnabled && gg_shadow_perlight_layout != 0;
}
static bool gg_RectsOverlap(int ax, int ay, int aw, int ah, int bx, int by, int bw, int bh)
{
	return ax < bx + bw && bx < ax + aw && ay < by + bh && by < ay + ah;
}
// Re-place this frame's packed rects: same key + same size as last frame -> last frame's place; the rest go into the free
// space (lowest y, then lowest x, among the corners of placed rects). All inside W x H (the current atlas). Returns false
// (rects untouched) when nothing could keep its place or something does not fit - the caller keeps the plain pack then.
static bool gg_StickyPlaceShadowRects(wi::vector<wi::rectpacker::Rect>& rects, const wi::vector<uint64_t>& keys, int W, int H)
{
	gg_localShadowStickyKept = 0;
	const size_t n = rects.size();
	if (n == 0 || gg_stickyPrev.empty() || W <= 0 || H <= 0)
		return false;
	wi::vector<int> px(n, -1), py(n, -1);
	wi::vector<size_t> placed, todo;
	placed.reserve(n);
	for (size_t i = 0; i < n; ++i)
	{
		const wi::rectpacker::Rect& r = rects[i];
		if (!r.was_packed)
			continue;
		bool kept = false;
		for (const GGStickyRect& p : gg_stickyPrev)
		{
			if (p.key != keys[i] || p.w != r.w || p.h != r.h)
				continue;
			if (p.x < 0 || p.y < 0 || p.x + p.w > W || p.y + p.h > H)
				break;
			// last frame's rects were one non-overlapping layout, but check anyway (duplicate keys must never share)
			bool clash = false;
			for (size_t q : placed)
				if (gg_RectsOverlap(p.x, p.y, p.w, p.h, px[q], py[q], rects[q].w, rects[q].h)) { clash = true; break; }
			if (!clash) { px[i] = p.x; py[i] = p.y; placed.push_back(i); kept = true; }
			break;
		}
		if (!kept)
			todo.push_back(i);
	}
	if (placed.empty())
		return false;
	const uint32_t keptCount = uint32_t(placed.size());
	std::sort(todo.begin(), todo.end(), [&](size_t a, size_t b) {
		const int aa = rects[a].w * rects[a].h, bb = rects[b].w * rects[b].h;
		return aa > bb || (aa == bb && keys[a] < keys[b]);
	});
	for (size_t t : todo)
	{
		const int w = rects[t].w, h = rects[t].h;
		int bestX = -1, bestY = -1;
		auto tryAt = [&](int x, int y)
		{
			if (x < 0 || y < 0 || x + w > W || y + h > H)
				return;
			if (bestY >= 0 && (y > bestY || (y == bestY && x >= bestX)))
				return;
			for (size_t q : placed)
				if (gg_RectsOverlap(x, y, w, h, px[q], py[q], rects[q].w, rects[q].h))
					return;
			bestX = x; bestY = y;
		};
		tryAt(0, 0);
		for (size_t q : placed)
		{
			tryAt(px[q] + rects[q].w, py[q]);
			tryAt(px[q], py[q] + rects[q].h);
			tryAt(px[q] + rects[q].w, 0);
			tryAt(0, py[q] + rects[q].h);
		}
		if (bestY < 0)
		{
			gg_localShadowStickyFailTotal++;
			return false;
		}
		px[t] = bestX; py[t] = bestY;
		placed.push_back(t);
	}
	for (size_t i = 0; i < n; ++i)
		if (px[i] >= 0) { rects[i].x = px[i]; rects[i].y = py[i]; }
	gg_localShadowStickyKept = keptCount;
	return true;
}
// GGMAX far-cascade caster cull (DX11 parity): objects only shadow into the near directional cascades;
// the far cascades (>=3) render terrain only, and the 3rd cascade drops sub-~5m objects. The far cascades
// cover huge distances where object shadows are imperceptible - this is the bulk of the every-other-frame
// staggered-cascade CPU spike. On by default (the DX11 build shipped it); toggle for A/B.
static bool shadowFarCascadeCull = true;

GPUBuffer indirectDebugStatsReadback[GraphicsDevice::GetBufferCount()];
bool indirectDebugStatsReadback_available[GraphicsDevice::GetBufferCount()] = {};

wi::vector<std::pair<XMFLOAT4X4, XMFLOAT4>> renderableBoxes;
wi::vector<std::pair<XMFLOAT4X4, XMFLOAT4>> renderableBoxes_depth;
wi::vector<std::pair<Sphere, XMFLOAT4>> renderableSpheres;
wi::vector<std::pair<Sphere, XMFLOAT4>> renderableSpheres_depth;
wi::vector<std::pair<Capsule, XMFLOAT4>> renderableCapsules;
wi::vector<std::pair<Capsule, XMFLOAT4>> renderableCapsules_depth;
wi::vector<RenderableLine> renderableLines;
wi::vector<RenderableLine> renderableLines_depth;
wi::vector<RenderableLine2D> renderableLines2D;
wi::vector<RenderablePoint> renderablePoints;
wi::vector<RenderablePoint> renderablePoints_depth;
wi::vector<RenderableTriangle> renderableTriangles_solid;
wi::vector<RenderableTriangle> renderableTriangles_wireframe;
wi::vector<RenderableTriangle> renderableTriangles_solid_depth;
wi::vector<RenderableTriangle> renderableTriangles_wireframe_depth;
wi::vector<uint8_t> debugTextStorage; // A stream of DebugText struct + text characters
wi::vector<PaintRadius> paintrads;
wi::vector<PaintTextureParams> painttextures;
wi::vector<PaintDecalParams> paintdecals;
wi::vector<const wi::VoxelGrid*> renderableVoxelgrids;
wi::vector<const wi::PathQuery*> renderablePathqueries;
wi::vector<const wi::TrailRenderer*> renderableTrails;

wi::SpinLock deferredMIPGenLock;
wi::vector<std::pair<Texture, bool>> deferredMIPGens;
wi::vector<std::pair<Texture, Texture>> deferredBCQueue;

static const uint32_t vertexCount_uvsphere = arraysize(UVSPHERE);
static const uint32_t vertexCount_cone = arraysize(CONE);

std::atomic_bool initialized{ false };

bool volumetric_clouds_precomputed = false;
Texture texture_shapeNoise;
Texture texture_detailNoise;
Texture texture_curlNoise;
Texture texture_weatherMap;

// Direct reference to a renderable instance:
struct alignas(16) RenderBatch
{
	uint32_t meshIndex;
	uint32_t instanceIndex;
	uint16_t distance;
	uint8_t camera_mask;
	uint8_t lod_override; // if overriding the base object LOD is needed, specify less than 0xFF in this
	uint32_t sort_bits; // an additional bitmask for sorting only, it should be used to reduce pipeline changes

	inline void Create(uint32_t meshIndex, uint32_t instanceIndex, float distance, uint32_t sort_bits, uint8_t camera_mask = 0xFF, uint8_t lod_override = 0xFF)
	{
		this->meshIndex = meshIndex;
		this->instanceIndex = instanceIndex;
		// ★★ GGMAX 2.32: CLAMP BEFORE THE HALF. A half-float's largest finite value is 65504;
		// XMConvertFloatToHalf of anything larger yields +INF, and GetDistance() then returns INF
		// to the distance-fade in RenderMeshes:
		//     dither = max(transparency, max(0, GetDistance() - fadeDistance) / radius)
		// INF - FLT_MAX is still INF, so dither becomes INF, `dither > 0.99f` fires, and the
		// instance is skipped — leaving instancedBatch.instanceCount at 0 so batch_flush returns
		// immediately. The object vanishes from the CAMERA passes with no error anywhere, while
		// the SHADOW pass (which passes distance 0) keeps drawing it perfectly.
		// That is the invisible collectable pistol on spotshadowtest: its AABB is corrupted to
		// span from the table to the parked library master at (100000,100000,100000), putting the
		// centre 86,730 units from the camera — 1.32x over the half limit.
		// ⚠ GameGuru is an INCH-scale world (1 unit = 1 inch), so 65504 units is only ~1.66 km;
		// upstream Wicked is metres, where the same limit is 65 km and effectively unreachable.
		// This is the second fp16-range bug on this project — see the 2.07g light-attenuation
		// range^2 overflow. When porting a metres-scale engine to an inch-scale game, EVERY
		// half-precision distance is a range bug waiting to happen.
		// Clamping (rather than widening the field) keeps RenderBatch at 16 bytes and its
		// static_assert intact; a distant object sorting as "65504 away" is harmless.
		this->distance = XMConvertFloatToHalf(std::min(distance, 65504.0f));
		this->sort_bits = sort_bits;
		this->camera_mask = camera_mask;
		this->lod_override = lod_override;
	}

	inline float GetDistance() const
	{
		return XMConvertHalfToFloat(HALF(distance));
	}
	constexpr uint32_t GetMeshIndex() const
	{
		return meshIndex;
	}
	constexpr uint32_t GetInstanceIndex() const
	{
		return instanceIndex;
	}

	// opaque sorting
	//	Priority is set to mesh index to have more instancing
	//	distance is second priority (front to back Z-buffering)
	constexpr bool operator<(const RenderBatch& other) const
	{
		union SortKey
		{
			struct
			{
				// The order of members is important here, it means the sort priority (low to high)!
				uint64_t distance : 16;
				uint64_t meshIndex : 16;
				uint64_t sort_bits : 32;
			} bits;
			uint64_t value;
		};
		static_assert(sizeof(SortKey) == sizeof(uint64_t));
		SortKey a = {};
		a.bits.distance = distance;
		a.bits.meshIndex = meshIndex;
		a.bits.sort_bits = sort_bits;
		SortKey b = {};
		b.bits.distance = other.distance;
		b.bits.meshIndex = other.meshIndex;
		b.bits.sort_bits = other.sort_bits;
		return a.value < b.value;
	}
	// transparent sorting
	//	Priority is distance for correct alpha blending (back to front rendering)
	//	mesh index is second priority for instancing
	constexpr bool operator>(const RenderBatch& other) const
	{
		union SortKey
		{
			struct
			{
				// The order of members is important here, it means the sort priority (low to high)!
				uint64_t meshIndex : 16;
				uint64_t sort_bits : 32;
				uint64_t distance : 16;
			} bits;
			uint64_t value;
		};
		static_assert(sizeof(SortKey) == sizeof(uint64_t));
		SortKey a = {};
		a.bits.distance = distance;
		a.bits.sort_bits = sort_bits;
		a.bits.meshIndex = meshIndex;
		SortKey b = {};
		b.bits.distance = other.distance;
		b.bits.sort_bits = other.sort_bits;
		b.bits.meshIndex = other.meshIndex;
		return a.value > b.value;
	}
};
static_assert(sizeof(RenderBatch) == 16ull);

// This is a utility that points to a linear array of render batches:
struct RenderQueue
{
	wi::vector<RenderBatch> batches;

	inline void init()
	{
		batches.clear();
	}
	inline void add(uint32_t meshIndex, uint32_t instanceIndex, float distance, uint32_t sort_bits, uint8_t camera_mask = 0xFF, uint8_t lod_override = 0xFF)
	{
		batches.emplace_back().Create(meshIndex, instanceIndex, distance, sort_bits, camera_mask, lod_override);
	}
	inline void add(const RenderBatch& batch)
	{
		batches.push_back(batch);
	}
	inline void sort_transparent()
	{
		std::sort(batches.begin(), batches.end(), std::greater<RenderBatch>());
	}
	inline void sort_opaque()
	{
		std::sort(batches.begin(), batches.end(), std::less<RenderBatch>());
	}
	inline bool empty() const
	{
		return batches.empty();
	}
	inline size_t size() const
	{
		return batches.size();
	}
};
static thread_local RenderQueue renderQueue;
static thread_local RenderQueue renderQueue_transparent;


const Sampler* GetSampler(SAMPLERTYPES id)
{
	return &samplers[id];
}
const Shader* GetShader(SHADERTYPE id)
{
	return &shaders[id];
}
const InputLayout* GetInputLayout(ILTYPES id)
{
	return &inputLayouts[id];
}
const RasterizerState* GetRasterizerState(RSTYPES id)
{
	return &rasterizers[id];
}
const DepthStencilState* GetDepthStencilState(DSSTYPES id)
{
	return &depthStencils[id];
}
const BlendState* GetBlendState(BSTYPES id)
{
	return &blendStates[id];
}
const GPUBuffer* GetBuffer(BUFFERTYPES id)
{
	return &buffers[id];
}
const Texture* GetTexture(TEXTYPES id)
{
	return &textures[id];
}

enum OBJECT_MESH_SHADER_PSO
{
	OBJECT_MESH_SHADER_PSO_DISABLED,
	OBJECT_MESH_SHADER_PSO_ENABLED,
	OBJECT_MESH_SHADER_PSO_COUNT
};

union ObjectRenderingVariant
{
	struct
	{
		uint32_t renderpass : 3;	// wi::enums::RENDERPASS (GGMAX BR-0063 round 5: 4 -> 3 bits for ggshadowbias; 7 passes)
		uint32_t shadertype : 7;	// MaterialComponent::SHADERTYPE (GGMAX BR-0062: 8 -> 7 bits for gglocalclip; 12 types)
		uint32_t blendmode : 4;		// wi::enums::BLENDMODE
		uint32_t cullmode : 2;		// wi::graphics::CullMode
		uint32_t tessellation : 1;	// bool
		uint32_t alphatest : 1;		// bool
		uint32_t sample_count : 4;	// 1, 2, 4, 8
		uint32_t mesh_shader : 1;	// bool
		uint32_t ggdepthmode : 2;	// GGMAX 2.09: GGDEPTHMODE — DX11 depth-behaviour parity, see below
		uint32_t ggsuperquick : 2;	// GGMAX 3.34: 0 = stock, 1 = FLAT, 2 = AMBIENT, 3 = LIT
		uint32_t ggterrain : 1;		// GGMAX 3.164: terrain triplanar PS (PSTYPE_OBJECT_GG_TERRAIN_TRIPLANAR)
		uint32_t ggshadowbias : 3;	// GGMAX BR-0040: RENDERPASS_SHADOW only - 0 = stock, 1..3 = RSTYPE_SHADOW*_GG_LOWRES_n (sun at 512/256/128); BR-0063 round 5: 4..5 = RSTYPE_SHADOW*_GG_STRONG_n (slope -8 / -16)
		uint32_t gglocalclip : 1;	// GGMAX BR-0062: RENDERPASS_SHADOW only - 1 = RSTYPE_SHADOW*_GG_LOCALCLIP* (depth clip ON, local lights)
	} bits;
	uint32_t value;
};
// GGMAX 2.09: the DX11 fork carried two depth behaviours that upstream has no equivalent for, and
// a material can only ever be in one of them — hence one field rather than two independent bits,
// so "both set" is not representable. 2.08 shipped this as a single `nodepthwrite` bit; widening it
// here is the same storage (the variant still fits in uint32_t) with the exclusivity made structural.
enum GGDEPTHMODE
{
	GGDEPTHMODE_STOCK = 0,		// upstream behaviour
	GGDEPTHMODE_NODEPTHWRITE,	// hair/leaves: DSSTYPE_TRANSPARENT_NODEPTHWRITE (was BLENDMODE_ALPHANOZ)
	GGDEPTHMODE_FORCEDEPTH,		// weapon carve, Z-PREPASS stamp: DSSTYPE_WRITEONLY (write + ALWAYS)
	GGDEPTHMODE_FORCEDEPTH_FILL,// weapon carve, MAIN back-face colour fill: DSSTYPE_FORCEDEPTH_FILL
};
static_assert(sizeof(ObjectRenderingVariant) == sizeof(uint32_t));
static_assert(MaterialComponent::SHADERTYPE_COUNT <= (1 << 7), "ObjectRenderingVariant::shadertype is 7 bits (GGMAX BR-0062)");
static_assert(RENDERPASS_COUNT <= (1 << 3), "ObjectRenderingVariant::renderpass is 3 bits (GGMAX BR-0063 round 5)");
inline wi::unordered_map<uint32_t, PipelineState>& GetObjectPSOMap(ObjectRenderingVariant variant)
{
	static wi::unordered_map<uint32_t, PipelineState> PSO_object[RENDERPASS_COUNT][MaterialComponent::SHADERTYPE_COUNT][OBJECT_MESH_SHADER_PSO_COUNT];
	return PSO_object[variant.bits.renderpass][variant.bits.shadertype][variant.bits.mesh_shader];
}
// GGMAX 2.09: FIND-ONLY. This used to be `return &map[variant.value];`, and `wi::unordered_map` is
// `ska::flat_hash_map` — OPEN ADDRESSING (see wiUnorderedMap.h). operator[] on a missing key inserts,
// and an insert that rehashes frees the entries array, so:
//   * every PipelineState* previously handed out DANGLES, and RenderMeshes holds two at a time
//     (pso and pso_backside) across further lookups;
//   * the insert happens from whichever render thread got there first, on a container with no
//     thread safety, while the parallel opaque / transparent / reflection recording jobs run.
// Neither could bite while every requested variant already existed, which is why it survived — but
// it made "ask for a permutation LoadShaders did not build" a memory-safety bug rather than a
// missing draw. Reading only removes the whole class. Callers already null-check; the one that did
// not (Workaround) now does.
inline PipelineState* GetObjectPSO(ObjectRenderingVariant variant)
{
	auto& map = GetObjectPSOMap(variant);
	auto it = map.find(variant.value);
	return it == map.end() ? nullptr : &it->second;
}
// Insert/assign — LoadShaders only, from the EVENT_THREAD_SAFE_POINT callback (single-threaded).
inline void SetObjectPSO(ObjectRenderingVariant variant, const PipelineState& pso)
{
	GetObjectPSOMap(variant)[variant.value] = pso;
}
// GGMAX BR-0027: the stock object pipeline `stock` with a custom shader's ggStockPS as its pixel shader. Built once per
// (custom shader, variant) from the stock desc (its pointers are the engine's own shader / state arrays, which live for
// the program), compiled lazily at bind like every object PSO. Called from the parallel render jobs, so the cache is a
// std::unordered_map under a mutex: node-based, an element's address never moves when it rehashes (unlike the ska map
// GetObjectPSOMap uses - see the 2.09 note above). nullptr while the stock variant has not been built yet (a skipped
// draw for those frames, as for any lazy object PSO).
// Cleared by LoadShaders (with customShaders): a reload rebuilds the stock pipelines and re-registers custom shaders,
// so an entry keyed by the old id must not outlive it.
static std::mutex gg_customps_locker;
static std::unordered_map<uint64_t, PipelineState> gg_customps_psos;
static const PipelineState* GG_GetCustomPSPipeline(int customShaderID, const CustomShader& customShader, const PipelineState* stock, uint32_t variantValue)
{
	if (stock == nullptr || !stock->IsValid() || customShader.ggStockPS == nullptr || !customShader.ggStockPS->IsValid())
		return nullptr;
	const uint64_t key = (uint64_t(uint32_t(customShaderID)) << 32) | uint64_t(variantValue);
	std::scoped_lock lock(gg_customps_locker);
	auto it = gg_customps_psos.find(key);
	if (it != gg_customps_psos.end())
		return it->second.IsValid() ? &it->second : nullptr;
	PipelineStateDesc desc = stock->desc;
	desc.ps = customShader.ggStockPS;
	PipelineState& pso = gg_customps_psos[key];
	if (!GetDevice()->CreatePipelineState(&desc, &pso))
	{
		wi::backlog::post("GG custom shader pipeline failed: " + customShader.name, wi::backlog::LogLevel::Error);
		// GGMAX BR-0027 review 11-13: CreatePipelineState sets pso->internal_state BEFORE its failure returns (a stage
		// shader not loaded, no root signature), so without this reset the entry read IsValid() == true on the next
		// lookup and a broken pipeline was bound every frame. Cleared, it stays in the cache invalid as intended.
		pso = PipelineState();
		return nullptr; // stays in the cache invalid: one message, never retried every frame
	}
	return &pso;
}
wi::jobsystem::context mesh_shader_ctx;
wi::jobsystem::context object_pso_job_ctx;
PipelineState PSO_object_wire;
PipelineState PSO_object_wire_tessellation;
PipelineState PSO_object_wire_mesh_shader;

wi::jobsystem::context raytracing_ctx;
wi::jobsystem::context objectps_ctx;

wi::vector<CustomShader> customShaders;
int RegisterCustomShader(const CustomShader& customShader)
{
	static std::mutex locker;
	std::scoped_lock lck(locker);
	int result = (int)customShaders.size();
	customShaders.push_back(customShader);
	return result;
}
const wi::vector<CustomShader>& GetCustomShaders()
{
	return customShaders;
}

SHADERTYPE GetASTYPE(RENDERPASS renderPass, bool tessellation, bool alphatest, bool transparent, bool mesh_shader)
{
	if (!mesh_shader)
		return SHADERTYPE_COUNT;

	return ASTYPE_OBJECT;
}
SHADERTYPE GetMSTYPE(RENDERPASS renderPass, bool tessellation, bool alphatest, bool transparent, bool mesh_shader)
{
	if (!mesh_shader)
		return SHADERTYPE_COUNT;

	SHADERTYPE realMS = SHADERTYPE_COUNT;

	switch (renderPass)
	{
	case RENDERPASS_MAIN:
		realMS = MSTYPE_OBJECT;
		break;
	case RENDERPASS_PREPASS:
	case RENDERPASS_PREPASS_DEPTHONLY:
		if (alphatest)
		{
			realMS = MSTYPE_OBJECT_PREPASS_ALPHATEST;
		}
		else
		{
			realMS = MSTYPE_OBJECT_PREPASS;
		}
		break;
	case RENDERPASS_SHADOW:
		if (transparent)
		{
			realMS = MSTYPE_SHADOW_TRANSPARENT;
		}
		else
		{
			if (alphatest)
			{
				realMS = MSTYPE_SHADOW_ALPHATEST;
			}
			else
			{
				realMS = MSTYPE_SHADOW;
			}
		}
		break;
	case RENDERPASS_RAINBLOCKER:
		realMS = MSTYPE_SHADOW;
		break;
	default:
		break;
	}

	return realMS;
}
SHADERTYPE GetVSTYPE(RENDERPASS renderPass, bool tessellation, bool alphatest, bool transparent)
{
	SHADERTYPE realVS = VSTYPE_OBJECT_SIMPLE;

	switch (renderPass)
	{
	case RENDERPASS_MAIN:
		if (tessellation)
		{
			realVS = VSTYPE_OBJECT_COMMON_TESSELLATION;
		}
		else
		{
			realVS = VSTYPE_OBJECT_COMMON;
		}
		break;
	case RENDERPASS_PREPASS:
	case RENDERPASS_PREPASS_DEPTHONLY:
		if (tessellation)
		{
			if (alphatest)
			{
				realVS = VSTYPE_OBJECT_PREPASS_ALPHATEST_TESSELLATION;
			}
			else
			{
				realVS = VSTYPE_OBJECT_PREPASS_TESSELLATION;
			}
		}
		else
		{
			if (alphatest)
			{
				realVS = VSTYPE_OBJECT_PREPASS_ALPHATEST;
			}
			else
			{
				realVS = VSTYPE_OBJECT_PREPASS;
			}
		}
		break;
	case RENDERPASS_ENVMAPCAPTURE:
		realVS = VSTYPE_ENVMAP;
		break;
	case RENDERPASS_SHADOW:
		if (transparent)
		{
			realVS = VSTYPE_SHADOW_TRANSPARENT;
		}
		else
		{
			if (alphatest)
			{
				realVS = VSTYPE_SHADOW_ALPHATEST;
			}
			else
			{
				realVS = VSTYPE_SHADOW;
			}
		}
		break;
	case RENDERPASS_VOXELIZE:
		realVS = VSTYPE_VOXELIZER;
		break;
	case RENDERPASS_RAINBLOCKER:
		realVS = VSTYPE_SHADOW;
		break;
	default:
		break;
	}

	return realVS;
}
SHADERTYPE GetGSTYPE(RENDERPASS renderPass, bool alphatest, bool transparent)
{
	SHADERTYPE realGS = SHADERTYPE_COUNT;

	switch (renderPass)
	{
#ifdef VOXELIZATION_GEOMETRY_SHADER_ENABLED
	case RENDERPASS_VOXELIZE:
		realGS = GSTYPE_VOXELIZER;
		break;
#endif // VOXELIZATION_GEOMETRY_SHADER_ENABLED

	default:
		break;
	}

	return realGS;
}
SHADERTYPE GetHSTYPE(RENDERPASS renderPass, bool tessellation, bool alphatest)
{
	if (tessellation)
	{
		switch (renderPass)
		{
		case RENDERPASS_PREPASS:
		case RENDERPASS_PREPASS_DEPTHONLY:
			if (alphatest)
			{
				return HSTYPE_OBJECT_PREPASS_ALPHATEST;
			}
			else
			{
				return HSTYPE_OBJECT_PREPASS;
			}
			break;
		case RENDERPASS_MAIN:
			return HSTYPE_OBJECT;
			break;
		default:
			break;
		}
	}

	return SHADERTYPE_COUNT;
}
SHADERTYPE GetDSTYPE(RENDERPASS renderPass, bool tessellation, bool alphatest)
{
	if (tessellation)
	{
		switch (renderPass)
		{
		case RENDERPASS_PREPASS:
		case RENDERPASS_PREPASS_DEPTHONLY:
			if (alphatest)
			{
				return DSTYPE_OBJECT_PREPASS_ALPHATEST;
			}
			else
			{
				return DSTYPE_OBJECT_PREPASS;
			}
		case RENDERPASS_MAIN:
			return DSTYPE_OBJECT;
		default:
			break;
		}
	}

	return SHADERTYPE_COUNT;
}
SHADERTYPE GetPSTYPE(RENDERPASS renderPass, bool alphatest, bool transparent, MaterialComponent::SHADERTYPE shaderType)
{
	SHADERTYPE realPS = SHADERTYPE_COUNT;

	switch (renderPass)
	{
	case RENDERPASS_MAIN:
		realPS = SHADERTYPE((transparent ? PSTYPE_OBJECT_TRANSPARENT_PERMUTATION_BEGIN : PSTYPE_OBJECT_PERMUTATION_BEGIN) + shaderType);
		break;
	case RENDERPASS_PREPASS:
		if (alphatest)
		{
			realPS = PSTYPE_OBJECT_PREPASS_ALPHATEST;
		}
		else
		{
			realPS = PSTYPE_OBJECT_PREPASS;
		}
		break;
	case RENDERPASS_PREPASS_DEPTHONLY:
		if (alphatest)
		{
			realPS = PSTYPE_OBJECT_PREPASS_DEPTHONLY_ALPHATEST;
		}
		break;
	case RENDERPASS_ENVMAPCAPTURE:
		realPS = PSTYPE_ENVMAP;
		break;
	case RENDERPASS_SHADOW:
		if (transparent)
		{
			realPS = shaderType == MaterialComponent::SHADERTYPE_WATER ? PSTYPE_SHADOW_WATER : PSTYPE_SHADOW_TRANSPARENT;
		}
		else
		{
			if (alphatest)
			{
				realPS = PSTYPE_SHADOW_ALPHATEST;
			}
			else
			{
				realPS = SHADERTYPE_COUNT;
			}
		}
		break;
	case RENDERPASS_VOXELIZE:
		realPS = PSTYPE_VOXELIZER;
		break;
	default:
		break;
	}

	return realPS;
}

PipelineState PSO_occlusionquery;
PipelineState PSO_impostor[RENDERPASS_COUNT];
PipelineState PSO_impostor_wire;
PipelineState PSO_captureimpostor;

PipelineState PSO_lightvisualizer[LightComponent::LIGHTTYPE_COUNT];
PipelineState PSO_volumetriclight[LightComponent::LIGHTTYPE_COUNT];

PipelineState PSO_renderlightmap;
PipelineState PSO_paintdecal;

PipelineState PSO_lensflare;

PipelineState PSO_downsampledepthbuffer;
PipelineState PSO_upsample_bilateral;
PipelineState PSO_volumetricclouds_upsample;
PipelineState PSO_outline;
PipelineState PSO_copyDepth;
PipelineState PSO_copyStencilBit[8];
PipelineState PSO_copyStencilBit_MSAA[8];
PipelineState PSO_extractStencilBit[8];
PipelineState PSO_waveeffect;
PipelineState PSO_mesh_blend_resolve;

//GGMAX delayed shadow cascades (WICKED_ENGINE_CHANGES.md 1.11): port of the
//production DX11 "delayed shadows" — directional cascades refresh at staggered
//rates (c0 every frame, c1 /2, c2 /3, c3 /4, c4 /9) instead of all-every-frame.
//Skipped cascades keep their atlas contents (renderpass switches to LoadOp::LOAD
//with per-rect clear draws) and sample with the frozen view-projection they were
//rendered with. Default OFF = stock behaviour.
Shader shadowClearPS_GG;
PipelineState PSO_shadowClear_GG;
static bool delayedShadowCascadesEnabled = false;
// GGMAX 1.57: receiver-side depth bias for directional cascade shadows, in reversed-Z NDC
// units (positive = receiver reads closer to the light = less self-shadow acne). The DX11-era
// fork's shadow compare had a graded depth feather (scaleFactor = 65536/(cascade+1)) that gave
// ~1-2 D16-ULPs of receiver tolerance; the new hard SampleCmp path has none, so ANIMATED
// (skinned) characters self-shadow-flicker where the depth margin oscillates with the pose
// (user repro: back/neck of an idling character). Default 2 ULPs of the D16 shadow atlas.
// Live-tunable via the game harness SET_SHADOWBIAS <ulps>; 0 = stock behavior.
// DEFAULT 0 (stock): bracketing 0-64 ULPs on the neck-flicker repro showed no measurable
// change at 1Hz sampling — kept as experiment infrastructure until a 60fps-eye verdict.
float gg_shadow_receiver_bias = 0.0f;
// GGMAX BR-0063 round 6: GG's per-level "Sun Shadow Softness" as the sun shadow feather in GG units, the same for
// every cascade and character slot (limits: shadowHF.hlsli gg_sun_feather_scale). 0 = Default. Receiver side only: no shadow map changes, nothing to invalidate.
float gg_sun_shadow_feather = 0.0f;
// GGMAX BR-0068: GG's per-level "Point Shadow Softness" as a multiple of the point shadow compare's receiver cushion: shadow_cube
// (and DX11's shadowCube) take the receiver 1.1% nearer the light (0.989). Applied through the cube depth remap below, so no shader
// or constant buffer changes; 1 (default) = the stock remap, bit for bit. Receiver side only: nothing to invalidate.
float gg_point_shadow_cushion_scale = 1.0f;
// GGMAX 1.62: tangent-frame visualization mode for skinned normal-map flicker forensics.
// 0=off, 1=world tangent, 2=vertex normal, 3=bumped normal, 4=handedness, 5=map sample.
// Set from the game harness (SET_TANGENTVIS); object PS early-outs with the debug color.
int gg_debugvis = 0;
// GGMAX 1.62c: route raster tangents to bind-pose buffers (skip so_tan patch) — see wiScene.cpp
// RunMeshUpdateSystem. Harness SET_BINDPOSE_TAN <0|1>.
bool gg_force_bindpose_tangents = false;
// GGMAX 1.62e: suspect kill-switch for the streamout-stomping hunt — 0 skips the whole
// RefreshWetmaps update pass (object + hair loops). Harness SET_WETMAPS <0|1>.
bool gg_wetmap_updates_enabled = true;
// GGMAX 3.159 (BR-0009 FPS): RefreshWetmaps updates EVERY object wetmap EVERY frame - for terrain that is every vertex
// of every chunk in the ring (625 x 17,161 at chunk_width 128+3: 0.75 ms on the desktop, Island Showdown). A chunk
// whose wetness cannot change is skipped: (1) wholly ABOVE the highest the ocean can reach (or no ocean) and never
// latched wet - it only dries, from 0, so it stays 0 (no rain); (2) wholly DEEP under the lowest the ocean can reach
// (by the shader's own shore term, 0.12 x radius) after 4 updates - underwater the shader only max()es toward a
// depth-independent constant and never dries. Rain disables both. 0 = stock. Harness SET_TERRAINWETCULL.
int gg_terrain_wetmap_cull = 0;
// GGMAX 3.175 (Lee 2026-12-29): what is left after the cull above is terrain near or under the sea (only terrain chunks have
// a wetmap in MAX): 4-8 million vertices a frame in the hub demos, 15.8 ms on Z Island (RX 6500 XT). Only a chunk the moving
// water SURFACE can touch changes from frame to frame. So: a shoreline chunk in the main view is updated every frame; every
// other one (always under water, only drying, or out of view) once in this many frames, spread evenly, with the time it
// missed handed to the shader so it dries at the same speed. Rain, a changed water level and a new wetmap's first frames
// update at once. 1 = every chunk every frame (before 3.175). Harness SET_WETMAPRATE.
int gg_terrain_wetmap_interval = 1;
std::atomic<uint64_t> gg_dbg_wetmap_waiting{ 0 };          // chunks not due this frame (running total)
// GGMAX 3.175: GG grass is force-dried (gg_grass_wetmap false) - writing the same zeros over every visible grass system every
// frame. 1 = only the first few frames of a fresh buffer. Harness SET_WETMAPRATE <interval> <grass once>.
int gg_grass_wetmap_dry_once = 0;
std::atomic<uint64_t> gg_dbg_wetmap_hair_dispatched{ 0 };  // grass / hair wetmap dispatches (running totals)
std::atomic<uint64_t> gg_dbg_wetmap_hair_vertices{ 0 };    // ...their vertices
std::atomic<uint64_t> gg_dbg_wetmap_hair_skipped{ 0 };     // grass systems skipped: already dried
bool gg_wireframe_terrain_only = false; // GGMAX PROTOTYPE (BR-0009 round 7): the wireframe OVERLAY draws terrain chunks (FILTER_TERRAIN) only. Harness SET_TERRAINWIREFRAME / editor U.
// GGMAX 3.179: the planar reflection drew every object in its frustum at the main view's detail, and its cost is geometry, not
// pixels (1024 -> 256 wide saved 1 of 6.6 ms on Canyon Offensive).
// - cull_below: an object wholly on the clipped side of the mirror plane has every pixel cut by the clip plane (SV_ClipDistance) - not drawn.
// - min_pixels: an object smaller than this many pixels ACROSS IN THE REFLECTION TARGET is not drawn (DX11 cut at largest AABB side / distance^2
//   < 0.002, about 21 pixels on the same target). 0 = off.
// - object_lod_offset: non-terrain meshes this many LODs coarser (the target is about half the screen's resolution).
bool gg_reflection_cull_below = true;
float gg_reflection_min_pixels = 8;
int gg_reflection_object_lod_offset = 0;
// - plain_terrain: a chunk near the camera draws its plain grid (34k triangles at LOD 0), not its near detail mesh (up to 440k, one LOD only):
//   value - 1 = the LOD of that grid. 0 = the detail mesh, as before.
int gg_reflection_plain_terrain = 2;
bool gg_reflection_crop = true;
float gg_reflection_crop_margin = 0.12f; // oceanSurfacePS moves its reflection lookup by surface.N.xz * 0.1
XMFLOAT4 gg_dbg_refl_crop = XMFLOAT4(-1, -1, 1, 1);
int gg_dbg_refl_crop_why = -1;
bool gg_terrain_tile_cull = true;
std::atomic<uint64_t> gg_dbg_tile_tris[2] = {};
int gg_dbg_sunshadow_capture = 0;
wi::vector<std::pair<uint32_t, uint32_t>> gg_dbg_sunshadow_list;
int gg_dbg_refl_capture = 0;
wi::vector<uint32_t> gg_dbg_refl_list;
std::atomic<uint32_t> gg_dbg_refl_below{ 0 }, gg_dbg_refl_small{ 0 }, gg_dbg_refl_kept{ 0 };
int gg_terrain_reflection_lod_offset = 0; // GGMAX 3.159 (BR-0009 FPS): planar reflections draw terrain this many LODs coarser (DrawScene). Harness SET_TERRAINREFLLOD.
float gg_terrain_wetmap_wave_bound = 1000.0f; // world units the displaced ocean surface may sit above/below waterHeight
std::atomic<uint64_t> gg_dbg_wetmap_dispatched{ 0 };  // object wetmap dispatches (running totals)
std::atomic<uint64_t> gg_dbg_wetmap_vertices{ 0 };    // ...their vertices
std::atomic<uint64_t> gg_dbg_wetmap_skip_dry{ 0 };    // terrain chunks skipped: above the water, never wet
std::atomic<uint64_t> gg_dbg_wetmap_skip_deep{ 0 };   // terrain chunks skipped: deep under, converged
// GG "Laptop" mode: how many frames the delayed FAR cascades (1..N) are held between refreshes.
// 2 = default delayed shadows (far cascades refresh every other frame); 4 = "twice as aggressive"
// (the editor "Laptop" checkbox). Clamped >=2 at the setter. Cascade 0 always refreshes every frame,
// and a >64" camera move still force-refreshes any stale cascade, so raising this only trades a little
// more far-shadow lag at a near-static camera for another ~halving of the staggered-cascade cost.
static int delayedShadowCascadeInterval = 2;
struct DelayedShadowCascadeState
{
	static constexpr uint32_t MAX_CASCADES = 8;
	XMFLOAT4X4 cachedVP[MAX_CASCADES] = {};
	XMFLOAT3 cachedEye[MAX_CASCADES] = {};
	bool update[MAX_CASCADES] = {};        // this frame's per-cascade refresh decisions
	bool active = false;                   // decisions were produced this frame
	bool fullClearThisFrame = true;        // atlas recreated / rect moved / first frame -> stock CLEAR path
	bool valid = false;                    // cachedVP usable
	wi::ecs::Entity lightEntity = wi::ecs::INVALID_ENTITY;
	int rectX = -1, rectY = -1, rectW = -1, rectH = -1;
	uint32_t atlasWidth = 0, atlasHeight = 0;
	uint64_t decisionFrame = ~0ull;
	// GGMAX 1.59: character-dedicated slots are PREPENDED to the cascade array, shifting the
	// sun cascades' raw slot indices. The stagger offsets by this count (dedicated slots and
	// sun cascade 0 refresh every frame; only sun cascades 1..N stagger), and a COUNT CHANGE
	// between frames forces a full refresh — the frozen per-slot matrices would otherwise be
	// applied to different cascades than they were captured from.
	uint32_t dedicatedCount = ~0u;
	// GGMAX BR-0048 follow-up: the stagger counts DECISIONS (one per frame) instead of the device frame count, which an extra
	// SubmitCommandLists in a frame (a BURST_FRAMES screenshot, saveTextureToMemory) bumps twice - that froze the parity.
	// It also lets the scene PREDICT this frame's skip before the decision (GG_DelayedShadowFarGroupWillSkip).
	uint64_t seq = 0;
};
static DelayedShadowCascadeState delayedShadowState;
bool gg_terrain_lod_hold = true;                  // GGMAX BR-0048 follow-up, see wiRenderer.h
std::atomic<uint32_t> gg_terrain_caster_change{ 0 };
std::atomic<uint64_t> gg_terrain_lod_held{ 0 };
bool gg_ds_terrain_instrument = false;
static std::atomic<uint64_t> gg_ds_terrain_refresh{ 0 }, gg_ds_stale_frames{ 0 }, gg_ds_stale_chunks{ 0 }, gg_ds_skip_frames{ 0 };
static wi::unordered_map<wi::ecs::Entity, uint16_t> gg_ds_far_lod;   // instrument: terrain lod at the last far refresh
// GGMAX 3.165 instrument (Lee 2026-11-07: Delayed Shadows did nothing in Terrain Bake mode): per decision, which reason
// forced a full refresh / why no decision ran; per DrawShadowmaps, whether the delayed path was live. GG_DelayedShadowStats.
static std::atomic<uint64_t> gg_ds_decided{ 0 }, gg_ds_forceall{ 0 }, gg_ds_staggered{ 0 }, gg_ds_draw_calls{ 0 }, gg_ds_draw_delayed{ 0 }, gg_ds_draw_fullclear{ 0 };
static std::atomic<uint64_t> gg_ds_force_reason[8] = {};   // 0 !valid 1 light 2 dedicated 3 rect 4 atlas 5 local full clear
static std::atomic<uint64_t> gg_ds_nodecide_reason[4] = {}; // 0 disabled 1 cascades > MAX 2 cascades <= dedicated 3 already decided this frame
static std::atomic<int> gg_ds_last_rect[4] = {};
static std::atomic<uint64_t> gg_ds_rect_changes{ 0 };

RaytracingPipelineState RTPSO_reflection;

enum SKYRENDERING
{
	SKYRENDERING_STATIC,
	SKYRENDERING_DYNAMIC,
	SKYRENDERING_SUN,
	SKYRENDERING_ENVMAPCAPTURE_STATIC,
	SKYRENDERING_ENVMAPCAPTURE_DYNAMIC,
	SKYRENDERING_COUNT
};
PipelineState PSO_sky[SKYRENDERING_COUNT];

enum DEBUGRENDERING
{
	DEBUGRENDERING_ENVPROBE,
	DEBUGRENDERING_DDGI,
	DEBUGRENDERING_GRID,
	DEBUGRENDERING_CUBE,
	DEBUGRENDERING_CUBE_DEPTH,
	DEBUGRENDERING_LINES,
	DEBUGRENDERING_LINES_DEPTH,
	DEBUGRENDERING_TRIANGLE_SOLID,
	DEBUGRENDERING_TRIANGLE_WIREFRAME,
	DEBUGRENDERING_TRIANGLE_SOLID_DEPTH,
	DEBUGRENDERING_TRIANGLE_WIREFRAME_DEPTH,
	DEBUGRENDERING_EMITTER,
	DEBUGRENDERING_PAINTRADIUS,
	DEBUGRENDERING_VOXEL,
	DEBUGRENDERING_FORCEFIELD_POINT,
	DEBUGRENDERING_FORCEFIELD_PLANE,
	DEBUGRENDERING_RAYTRACE_BVH,
	DEBUGRENDERING_COUNT
};
PipelineState PSO_debug[DEBUGRENDERING_COUNT];

size_t GetShaderErrorCount()
{
	return SHADER_ERRORS.load();
}
size_t GetShaderMissingCount()
{
	return SHADER_MISSING.load();
}

bool LoadShader(
	ShaderStage stage,
	Shader& shader,
	const std::string& filename,
	ShaderModel minshadermodel,
	const wi::vector<std::string>& permutation_defines
)
{
	std::string shaderbinaryfilename = SHADERPATH + filename;

	if (!permutation_defines.empty())
	{
		std::string ext = wi::helper::GetExtensionFromFileName(shaderbinaryfilename);
		shaderbinaryfilename = wi::helper::RemoveExtension(shaderbinaryfilename);
		for (auto& def : permutation_defines)
		{
			shaderbinaryfilename += "_" + def;
		}
		shaderbinaryfilename += "." + ext;
	}

	if (device != nullptr)
	{
#ifdef SHADERDUMP_ENABLED
		// Loading shader from precompiled dump:
		auto it = wiShaderDump::shaderdump.find(shaderbinaryfilename);
		if (it != wiShaderDump::shaderdump.end())
		{
			wi::vector<uint8_t> decompressed;
			bool success = wi::helper::Decompress(it->second.data, it->second.size, decompressed);
			if (success)
			{
				return device->CreateShader(stage, decompressed.data(), decompressed.size(), &shader);
			}
			wi::backlog::post("shader dump decompression failure: " + shaderbinaryfilename, wi::backlog::LogLevel::Error);
		}
		else
		{
			wi::backlog::post("shader dump doesn't contain shader: " + shaderbinaryfilename, wi::backlog::LogLevel::Error);
		}
#endif // SHADERDUMP_ENABLED
	}

	wi::shadercompiler::RegisterShader(shaderbinaryfilename);

	if (wi::shadercompiler::IsShaderOutdated(shaderbinaryfilename))
	{
		wi::shadercompiler::CompilerInput input;
		input.format = device->GetShaderFormat();
		input.stage = stage;
		input.minshadermodel = minshadermodel;
		input.defines = permutation_defines;

		std::string sourcedir = SHADERSOURCEPATH;
		wi::helper::MakePathAbsolute(sourcedir);
		input.include_directories.push_back(sourcedir);
		input.include_directories.push_back(sourcedir + wi::helper::GetDirectoryFromPath(filename));
		input.shadersourcefilename = wi::helper::ReplaceExtension(sourcedir + filename, "hlsl");

		wi::shadercompiler::CompilerOutput output;
		wi::shadercompiler::Compile(input, output);

		if (output.IsValid())
		{
			wi::shadercompiler::SaveShaderAndMetadata(shaderbinaryfilename, output);

			if (!output.error_message.empty())
			{
				wi::backlog::post(output.error_message, wi::backlog::LogLevel::Warning);
			}
			wi::backlog::post("shader compiled: " + shaderbinaryfilename);
			return device->CreateShader(stage, output.shaderdata, output.shadersize, &shader);
		}
		else
		{
			wi::backlog::post("shader compile FAILED: " + shaderbinaryfilename + "\n" + output.error_message, wi::backlog::LogLevel::Error);
			SHADER_ERRORS.fetch_add(1);
		}
	}

	if (device != nullptr)
	{
		wi::vector<uint8_t> buffer;
		if (wi::helper::FileRead(shaderbinaryfilename, buffer))
		{
			bool success = device->CreateShader(stage, buffer.data(), buffer.size(), &shader);
			if (success)
			{
				device->SetName(&shader, shaderbinaryfilename.c_str());
			}
			return success;
		}
		else
		{
			SHADER_MISSING.fetch_add(1);
		}
	}

	return false;
}


void LoadShaders()
{
	// GGMAX 3.185: GameGuru changes the working folder when it opens a level. A shader still compiling then was saved to Files/shaders, and
	// compiled again at every start
	wi::helper::MakePathAbsolute(SHADERPATH);

	wi::jobsystem::Wait(raytracing_ctx);
	raytracing_ctx.priority = wi::jobsystem::Priority::Low;

	wi::jobsystem::Wait(objectps_ctx);
	objectps_ctx.priority = wi::jobsystem::Priority::Low;

	wi::jobsystem::context ctx;

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_DEBUG], "objectVS_debug.cso");
		});

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_COMMON], "objectVS_common.cso");
		});

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_PREPASS], "objectVS_prepass.cso");
		});

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_PREPASS_ALPHATEST], "objectVS_prepass_alphatest.cso");
		});

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_SIMPLE], "objectVS_simple.cso");
		});

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		inputLayouts[ILTYPE_VERTEXCOLOR].elements =
		{
			{ "POSITION", 0, Format::R32G32B32A32_FLOAT, 0, InputLayout::APPEND_ALIGNED_ELEMENT, InputClassification::PER_VERTEX_DATA },
			{ "TEXCOORD", 0, Format::R32G32B32A32_FLOAT, 0, InputLayout::APPEND_ALIGNED_ELEMENT, InputClassification::PER_VERTEX_DATA },
		};
		LoadShader(ShaderStage::VS, shaders[VSTYPE_VERTEXCOLOR], "vertexcolorVS.cso");
		});

	inputLayouts[ILTYPE_POSITION].elements =
	{
		{ "POSITION", 0, Format::R32G32B32A32_FLOAT, 0, InputLayout::APPEND_ALIGNED_ELEMENT, InputClassification::PER_VERTEX_DATA },
	};

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_COMMON_TESSELLATION], "objectVS_common_tessellation.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_PREPASS_TESSELLATION], "objectVS_prepass_tessellation.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_PREPASS_ALPHATEST_TESSELLATION], "objectVS_prepass_alphatest_tessellation.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_SIMPLE_TESSELLATION], "objectVS_simple_tessellation.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_IMPOSTOR], "impostorVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_VOLUMETRICLIGHT_DIRECTIONAL], "volumetriclight_directionalVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_VOLUMETRICLIGHT_POINT], "volumetriclight_pointVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_VOLUMETRICLIGHT_SPOT], "volumetriclight_spotVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_VOLUMETRICLIGHT_RECTANGLE], "volumetriclight_rectangleVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_LIGHTVISUALIZER_SPOTLIGHT], "vSpotLightVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_LIGHTVISUALIZER_POINTLIGHT], "vPointLightVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_LIGHTVISUALIZER_RECTLIGHT], "vRectLightVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_SPHERE], "sphereVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_OCCLUDEE], "occludeeVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_SKY], "skyVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_VOXELIZER], "objectVS_voxelizer.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_VOXEL], "voxelVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_FORCEFIELDVISUALIZER_POINT], "forceFieldPointVisualizerVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_FORCEFIELDVISUALIZER_PLANE], "forceFieldPlaneVisualizerVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_RAYTRACE_SCREEN], "raytrace_screenVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_POSTPROCESS], "postprocessVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_LENSFLARE], "lensFlareVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_DDGI_DEBUG], "ddgi_debugVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_SCREEN], "screenVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_PAINTDECAL], "paintdecalVS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_ENVMAP], "envMapVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_ENVMAP_SKY], "envMap_skyVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_SHADOW], "shadowVS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_SHADOW_ALPHATEST], "shadowVS_alphatest.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::VS, shaders[VSTYPE_SHADOW_TRANSPARENT], "shadowVS_transparent.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_IMPOSTOR], "impostorPS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_HOLOGRAM], "objectPS_hologram.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_DEBUG], "objectPS_debug.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_PAINTRADIUS], "objectPS_paintradius.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_SIMPLE], "objectPS_simple.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_PREPASS], "objectPS_prepass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_PREPASS_ALPHATEST], "objectPS_prepass_alphatest.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_PREPASS_DEPTHONLY_ALPHATEST], "objectPS_prepass_depthonly_alphatest.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_IMPOSTOR_PREPASS], "impostorPS_prepass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_IMPOSTOR_PREPASS_DEPTHONLY], "impostorPS_prepass_depthonly.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_IMPOSTOR_SIMPLE], "impostorPS_simple.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_LIGHTVISUALIZER], "lightVisualizerPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_LIGHTVISUALIZER_RECTLIGHT], "vRectLightPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_VOLUMETRICLIGHT_DIRECTIONAL], "volumetricLight_DirectionalPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_VOLUMETRICLIGHT_POINT], "volumetricLight_PointPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_VOLUMETRICLIGHT_SPOT], "volumetricLight_SpotPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_VOLUMETRICLIGHT_RECTANGLE], "volumetriclight_rectanglePS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_ENVMAP], "envMapPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_ENVMAP_SKY_STATIC], "envMap_skyPS_static.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_ENVMAP_SKY_DYNAMIC], "envMap_skyPS_dynamic.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_CAPTUREIMPOSTOR], "captureImpostorPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_CUBEMAP], "cubeMapPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_VERTEXCOLOR], "vertexcolorPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_SKY_STATIC], "skyPS_static.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_SKY_DYNAMIC], "skyPS_dynamic.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_SUN], "sunPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_SHADOW_ALPHATEST], "shadowPS_alphatest.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_SHADOW_TRANSPARENT], "shadowPS_transparent.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_SHADOW_WATER], "shadowPS_water.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_VOXELIZER], "objectPS_voxelizer.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_VOXEL], "voxelPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_FORCEFIELDVISUALIZER], "forceFieldVisualizerPS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_RAYTRACE_DEBUGBVH], "raytrace_debugbvhPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_DOWNSAMPLEDEPTHBUFFER], "downsampleDepthBuffer4xPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_POSTPROCESS_UPSAMPLE_BILATERAL], "upsample_bilateralPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_POSTPROCESS_OUTLINE], "outlinePS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_LENSFLARE], "lensFlarePS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_DDGI_DEBUG], "ddgi_debugPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_UPSAMPLE], "volumetricCloud_upsamplePS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_COPY_DEPTH], "copyDepthPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_COPY_STENCIL_BIT], "copyStencilBitPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_COPY_STENCIL_BIT_MSAA], "copyStencilBitPS.cso", ShaderModel::SM_6_0, {"MSAA"}); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_EXTRACT_STENCIL_BIT], "extractStencilBitPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_PAINTDECAL], "paintdecalPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_WAVE_EFFECT], "waveeffectPS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::PS, shaders[PSTYPE_POSTPROCESS_MESH_BLEND], "mesh_blendPS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::GS, shaders[GSTYPE_VOXELIZER], "objectGS_voxelizer.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::GS, shaders[GSTYPE_VOXEL], "voxelGS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_LUMINANCE_PASS1], "luminancePass1CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_LUMINANCE_PASS2], "luminancePass2CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SHADINGRATECLASSIFICATION], "shadingRateClassificationCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SHADINGRATECLASSIFICATION_DEBUG], "shadingRateClassificationCS_DEBUG.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_LIGHTCULLING], "lightCullingCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_LIGHTCULLING_DEBUG], "lightCullingCS_DEBUG.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_LIGHTCULLING_ADVANCED], "lightCullingCS_ADVANCED.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_LIGHTCULLING_ADVANCED_DEBUG], "lightCullingCS_ADVANCED_DEBUG.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_RESOLVEMSAADEPTHSTENCIL], "resolveMSAADepthStencilCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VXGI_OFFSETPREV], "vxgi_offsetprevCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VXGI_TEMPORAL], "vxgi_temporalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VXGI_SDF_JUMPFLOOD], "vxgi_sdf_jumpfloodCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VXGI_RESOLVE_DIFFUSE], "vxgi_resolve_diffuseCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VXGI_RESOLVE_SPECULAR], "vxgi_resolve_specularCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SKYATMOSPHERE_TRANSMITTANCELUT], "skyAtmosphere_transmittanceLutCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], "skyAtmosphere_multiScatteredLuminanceLutCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SKYATMOSPHERE_SKYVIEWLUT], "skyAtmosphere_skyViewLutCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SKYATMOSPHERE_SKYLUMINANCELUT], "skyAtmosphere_skyLuminanceLutCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SKYATMOSPHERE_CAMERAVOLUMELUT], "skyAtmosphere_cameraVolumeLutCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_GENERATEMIPCHAIN2D_FLOAT4], "generateMIPChain2DCS_float4.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_GENERATEMIPCHAIN3D_FLOAT4], "generateMIPChain3DCS_float4.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_GENERATEMIPCHAINCUBE_FLOAT4], "generateMIPChainCubeCS_float4.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_GENERATEMIPCHAINCUBEARRAY_FLOAT4], "generateMIPChainCubeArrayCS_float4.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_BLOCKCOMPRESS_BC1], "blockcompressCS_BC1.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_BLOCKCOMPRESS_BC3], "blockcompressCS_BC3.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_BLOCKCOMPRESS_BC4], "blockcompressCS_BC4.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_BLOCKCOMPRESS_BC5], "blockcompressCS_BC5.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_BLOCKCOMPRESS_BC6H], "blockcompressCS_BC6H.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_BLOCKCOMPRESS_BC6H_CUBEMAP], "blockcompressCS_BC6H_cubemap.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_FILTERENVMAP], "filterEnvMapCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_COPYTEXTURE2D_FLOAT4], "copytexture2D_float4CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_COPYTEXTURE2D_FLOAT4_BORDEREXPAND], "copytexture2D_float4_borderexpandCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SKINNING], "skinningCS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_PAINT_TEXTURE], "paint_textureCS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_FLOAT1], "blur_gaussian_float1CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_FLOAT4], "blur_gaussian_float4CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_WIDE_FLOAT1], "blur_gaussian_wide_float1CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_WIDE_FLOAT4], "blur_gaussian_wide_float4CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_BILATERAL_FLOAT1], "blur_bilateral_float1CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_BILATERAL_FLOAT4], "blur_bilateral_float4CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_BILATERAL_WIDE_FLOAT1], "blur_bilateral_wide_float1CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLUR_BILATERAL_WIDE_FLOAT4], "blur_bilateral_wide_float4CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSAO], "ssaoCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_HBAO], "hbaoCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO_PREPAREDEPTHBUFFERS1], "msao_preparedepthbuffers1CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO_PREPAREDEPTHBUFFERS2], "msao_preparedepthbuffers2CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO_INTERLEAVE], "msao_interleaveCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO], "msaoCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE], "msao_blurupsampleCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE_BLENDOUT], "msao_blurupsampleCS_blendout.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE_PREMIN], "msao_blurupsampleCS_premin.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE_PREMIN_BLENDOUT], "msao_blurupsampleCS_premin_blendout.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_TILEMAXROUGHNESS_HORIZONTAL], "ssr_tileMaxRoughness_horizontalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_TILEMAXROUGHNESS_VERTICAL], "ssr_tileMaxRoughness_verticalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_DEPTHHIERARCHY], "ssr_depthHierarchyCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_RAYTRACE], "ssr_raytraceCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_RAYTRACE_EARLYEXIT], "ssr_raytraceCS_earlyexit.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_RAYTRACE_CHEAP], "ssr_raytraceCS_cheap.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_RESOLVE], "ssr_resolveCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_TEMPORAL], "ssr_temporalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSR_UPSAMPLE], "ssr_upsampleCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_LIGHTSHAFTS], "lightShaftsCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_TILEMAXCOC_HORIZONTAL], "depthoffield_tileMaxCOC_horizontalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_TILEMAXCOC_VERTICAL], "depthoffield_tileMaxCOC_verticalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_NEIGHBORHOODMAXCOC], "depthoffield_neighborhoodMaxCOCCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_PREPASS], "depthoffield_prepassCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_PREPASS_EARLYEXIT], "depthoffield_prepassCS_earlyexit.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_MAIN], "depthoffield_mainCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_MAIN_EARLYEXIT], "depthoffield_mainCS_earlyexit.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_MAIN_CHEAP], "depthoffield_mainCS_cheap.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_POSTFILTER], "depthoffield_postfilterCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_UPSAMPLE], "depthoffield_upsampleCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_TILEMAXVELOCITY_HORIZONTAL], "motionblur_tileMaxVelocity_horizontalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_TILEMAXVELOCITY_VERTICAL], "motionblur_tileMaxVelocity_verticalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_NEIGHBORHOODMAXVELOCITY], "motionblur_neighborhoodMaxVelocityCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MOTIONBLUR], "motionblurCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_EARLYEXIT], "motionblurCS_earlyexit.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_CHEAP], "motionblurCS_cheap.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_BLOOMSEPARATE], "bloomseparateCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_GG_REFLECTIONBOUNDS], "gg_reflectionboundsCS.cso"); }); // GGMAX 3.179
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_AERIALPERSPECTIVE], "aerialPerspectiveCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_AERIALPERSPECTIVE_CAPTURE], "aerialPerspectiveCS_capture.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_AERIALPERSPECTIVE_CAPTURE_MSAA], "aerialPerspectiveCS_capture_MSAA.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_SHAPENOISE], "volumetricCloud_shapenoiseCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_DETAILNOISE], "volumetricCloud_detailnoiseCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_CURLNOISE], "volumetricCloud_curlnoiseCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_WEATHERMAP], "volumetricCloud_weathermapCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_RENDER], "volumetricCloud_renderCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_RENDER_CAPTURE], "volumetricCloud_renderCS_capture.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_RENDER_CAPTURE_MSAA], "volumetricCloud_renderCS_capture_MSAA.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_REPROJECT], "volumetricCloud_reprojectCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_SHADOW_RENDER], "volumetricCloud_shadow_renderCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FXAA], "fxaaCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_TEMPORALAA], "temporalaaCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SHARPEN], "sharpenCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_CRT], "crt_screenCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_TONEMAP], "tonemapCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_UNDERWATER], "underwaterCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MESH_BLEND_PREPARE], "mesh_blend_prepareCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_MESH_BLEND_EXPAND], "mesh_blend_expandCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR_UPSCALING], "fsr_upscalingCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR_SHARPEN], "fsr_sharpenCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_AUTOGEN_REACTIVE_PASS], "ffx-fsr2/ffx_fsr2_autogen_reactive_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_COMPUTE_LUMINANCE_PYRAMID_PASS], "ffx-fsr2/ffx_fsr2_compute_luminance_pyramid_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_PREPARE_INPUT_COLOR_PASS], "ffx-fsr2/ffx_fsr2_prepare_input_color_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_RECONSTRUCT_PREVIOUS_DEPTH_PASS], "ffx-fsr2/ffx_fsr2_reconstruct_previous_depth_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_DEPTH_CLIP_PASS], "ffx-fsr2/ffx_fsr2_depth_clip_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_LOCK_PASS], "ffx-fsr2/ffx_fsr2_lock_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_ACCUMULATE_PASS], "ffx-fsr2/ffx_fsr2_accumulate_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_FSR2_RCAS_PASS], "ffx-fsr2/ffx_fsr2_rcas_pass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_CHROMATIC_ABERRATION], "chromatic_aberrationCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_UPSAMPLE_BILATERAL_FLOAT1], "upsample_bilateral_float1CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_UPSAMPLE_BILATERAL_FLOAT4], "upsample_bilateral_float4CS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_DOWNSAMPLE4X], "downsample4xCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_LINEARDEPTH], "lineardepthCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_NORMALSFROMDEPTH], "normalsfromdepthCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SCREENSPACESHADOW], "screenspaceshadowCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSGI_DEINTERLEAVE], "ssgi_deinterleaveCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSGI], "ssgiCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSGI_WIDE], "ssgiCS.cso", wi::graphics::ShaderModel::SM_5_0, { "WIDE" }); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSGI_UPSAMPLE], "ssgi_upsampleCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_SSGI_UPSAMPLE_WIDE], "ssgi_upsampleCS.cso", wi::graphics::ShaderModel::SM_5_0, { "WIDE" }); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTDIFFUSE_SPATIAL], "rtdiffuse_spatialCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTDIFFUSE_TEMPORAL], "rtdiffuse_temporalCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTDIFFUSE_UPSAMPLE], "rtdiffuse_upsampleCS.cso"); });

	if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTDIFFUSE], "rtdiffuseCS.cso", ShaderModel::SM_6_5); });

		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTREFLECTION], "rtreflectionCS.cso", ShaderModel::SM_6_5); });

		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTSHADOW], "rtshadowCS.cso", ShaderModel::SM_6_5); });
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTSHADOW_DENOISE_TILECLASSIFICATION], "rtshadow_denoise_tileclassificationCS.cso"); });
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTSHADOW_DENOISE_FILTER], "rtshadow_denoise_filterCS.cso"); });
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTSHADOW_DENOISE_TEMPORAL], "rtshadow_denoise_temporalCS.cso"); });

		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTAO], "rtaoCS.cso", ShaderModel::SM_6_5); });
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTAO_DENOISE_TILECLASSIFICATION], "rtao_denoise_tileclassificationCS.cso"); });
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTAO_DENOISE_FILTER], "rtao_denoise_filterCS.cso"); });

	}

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_POSTPROCESS_RTSHADOW_UPSAMPLE], "rtshadow_upsampleCS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_COVERAGE], "surfel_coverageCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_INDIRECTPREPARE], "surfel_indirectprepareCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_UPDATE], "surfel_updateCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_GRIDOFFSETS], "surfel_gridoffsetsCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_BINNING], "surfel_binningCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_INTEGRATE], "surfel_integrateCS.cso"); });
	if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_RAYTRACE], "surfel_raytraceCS_rtapi.cso", ShaderModel::SM_6_5); });
	}
	else
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_SURFEL_RAYTRACE], "surfel_raytraceCS.cso"); });
	}

	if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_RAYTRACE], "raytraceCS_rtapi.cso", ShaderModel::SM_6_5); });
	}
	else
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_RAYTRACE], "raytraceCS.cso"); });
	}

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VISIBILITY_RESOLVE], "visibility_resolveCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_GG_DEPTHRESOLVE], "gg_depthresolveCS.cso"); }); // GGMAX 3.185
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VISIBILITY_RESOLVE_MSAA], "visibility_resolveCS_MSAA.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VISIBILITY_SKY], "visibility_skyCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VISIBILITY_VELOCITY], "visibility_velocityCS.cso"); });

	if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DDGI_RAYTRACE], "ddgi_raytraceCS_rtapi.cso", ShaderModel::SM_6_5); });
	}
	else
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DDGI_RAYTRACE], "ddgi_raytraceCS.cso"); });
	}
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DDGI_RAYALLOCATION], "ddgi_rayallocationCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DDGI_INDIRECTPREPARE], "ddgi_indirectprepareCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DDGI_UPDATE], "ddgi_updateCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DDGI_UPDATE_DEPTH], "ddgi_updateCS_depth.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_TERRAIN_VIRTUALTEXTURE_UPDATE_BASECOLORMAP], "terrainVirtualTextureUpdateCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_GG_TERRAIN_BAKECHUNK], "terrainBakeChunkCS.cso"); }); // GGMAX 3.25
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_TERRAIN_VIRTUALTEXTURE_UPDATE_NORMALMAP], "terrainVirtualTextureUpdateCS_normalmap.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_TERRAIN_VIRTUALTEXTURE_UPDATE_SURFACEMAP], "terrainVirtualTextureUpdateCS_surfacemap.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_TERRAIN_VIRTUALTEXTURE_UPDATE_EMISSIVEMAP], "terrainVirtualTextureUpdateCS_emissivemap.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_MESHLET_PREPARE], "meshlet_prepareCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_IMPOSTOR_PREPARE], "impostor_prepareCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VIRTUALTEXTURE_TILEREQUESTS], "virtualTextureTileRequestsCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VIRTUALTEXTURE_TILEALLOCATE], "virtualTextureTileAllocateCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_VIRTUALTEXTURE_RESIDENCYUPDATE], "virtualTextureResidencyUpdateCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_WIND], "windCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_YUV_TO_RGB], "yuv_to_rgbCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_YUV_TO_RGB_ARRAY], "yuv_to_rgbCS.cso", ShaderModel::SM_6_0, {"ARRAY"}); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_WETMAP_UPDATE], "wetmap_updateCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_CAUSTICS], "causticsCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DEPTH_REPROJECT], "depth_reprojectCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_DEPTH_PYRAMID], "depth_pyramidCS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::CS, shaders[CSTYPE_LIGHTMAP_EXPAND], "lightmap_expandCS.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::HS, shaders[HSTYPE_OBJECT], "objectHS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::HS, shaders[HSTYPE_OBJECT_PREPASS], "objectHS_prepass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::HS, shaders[HSTYPE_OBJECT_PREPASS_ALPHATEST], "objectHS_prepass_alphatest.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::HS, shaders[HSTYPE_OBJECT_SIMPLE], "objectHS_simple.cso"); });

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::DS, shaders[DSTYPE_OBJECT], "objectDS.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::DS, shaders[DSTYPE_OBJECT_PREPASS], "objectDS_prepass.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::DS, shaders[DSTYPE_OBJECT_PREPASS_ALPHATEST], "objectDS_prepass_alphatest.cso"); });
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::DS, shaders[DSTYPE_OBJECT_SIMPLE], "objectDS_simple.cso"); });

	wi::jobsystem::Dispatch(objectps_ctx, MaterialComponent::SHADERTYPE_COUNT, 1, [](wi::jobsystem::JobArgs args) {

		LoadShader(
			ShaderStage::PS,
			shaders[PSTYPE_OBJECT_PERMUTATION_BEGIN + args.jobIndex],
			"objectPS.cso",
			ShaderModel::SM_6_0,
			MaterialComponent::shaderTypeDefines[args.jobIndex] // permutation defines
		);

	});

	wi::jobsystem::Dispatch(objectps_ctx, MaterialComponent::SHADERTYPE_COUNT, 1, [](wi::jobsystem::JobArgs args) {

		auto defines = MaterialComponent::shaderTypeDefines[args.jobIndex];
		defines.push_back("TRANSPARENT");
		LoadShader(
			ShaderStage::PS,
			shaders[PSTYPE_OBJECT_TRANSPARENT_PERMUTATION_BEGIN + args.jobIndex],
			"objectPS.cso",
			ShaderModel::SM_6_0,
			defines // permutation defines
		);

	});

	wi::jobsystem::Dispatch(objectps_ctx, MaterialComponent::SHADERTYPE_COUNT, 1, [](wi::jobsystem::JobArgs args) {

		auto defines = MaterialComponent::shaderTypeDefines[args.jobIndex]; // GGMAX 3.185
		defines.push_back("TRANSPARENT");
		defines.push_back("GG_EARLY_NOWRITE");
		LoadShader(
			ShaderStage::PS,
			shaders[PSTYPE_OBJECT_GG_TRANSPARENT_EARLY_BEGIN + args.jobIndex],
			"objectPS.cso",
			ShaderModel::SM_6_0,
			defines // permutation defines
		);

	});

	// ★★★ GGMAX 3.34: SUPER QUICK OBJECTS - the three cut-down opaque pixel shaders.
	//
	// Same source file as the stock object PS, one extra define each, so they can never drift out
	// of signature with the vertex shader they will be paired with. LoadShader mangles the define
	// into the .cso name (objectPS_GG_SQ_FLAT.cso and friends) and compiles on first use, so these
	// cost nothing until somebody ticks the box.
	//
	// ⚠ These MUST be dispatched on objectps_ctx: the object PSO creation loop waits on exactly that
	// context before reading shaders[], and a PS still loading when a PSO is built would bake a
	// null pixel shader into a pipeline that then silently drops every draw.
	wi::jobsystem::Execute(objectps_ctx, [](wi::jobsystem::JobArgs args) {
		// GGMAX 3.35: the matching reduced-layout vertex shader. Dispatched on objectps_ctx with
		// the rung pixel shaders, because the object PSO loop waits on exactly that context.
		LoadShader(ShaderStage::VS, shaders[VSTYPE_OBJECT_GG_SUPERQUICK], "objectVS_gg_superquick.cso");
		});
	// GGMAX 3.164: the terrain triplanar permutation (main camera, opaque terrain chunks only)
	wi::jobsystem::Execute(objectps_ctx, [](wi::jobsystem::JobArgs args) {
		wi::vector<std::string> defines;
		defines.push_back("GG_TERRAIN_TRIPLANAR");
		LoadShader(ShaderStage::PS, shaders[PSTYPE_OBJECT_GG_TERRAIN_TRIPLANAR], "objectPS.cso", ShaderModel::SM_6_0, defines);
		});
	{
		static const char* gg_sq_defines[3] = { "GG_SQ_FLAT", "GG_SQ_AMBIENT", "GG_SQ_LIT" };
		for (uint32_t gg_sq = 0; gg_sq < 3; ++gg_sq)
		{
			wi::jobsystem::Execute(objectps_ctx, [gg_sq](wi::jobsystem::JobArgs args) {
				wi::vector<std::string> defines;
				defines.push_back(gg_sq_defines[gg_sq]);
				LoadShader(
					ShaderStage::PS,
					shaders[PSTYPE_OBJECT_GG_SUPERQUICK_BEGIN + gg_sq],
					"objectPS.cso",
					ShaderModel::SM_6_0,
					defines
				);
				});
		}
	}

	wi::jobsystem::Wait(ctx);

	if (device->CheckCapability(GraphicsDeviceCapability::MESH_SHADER))
	{
		// Note: Mesh shader loading is very slow in Vulkan, so all mesh shader loading will be executed on a separate context
		//	and only waited by mesh shader PSO jobs, not holding back the rest of initialization
		wi::jobsystem::Wait(mesh_shader_ctx);
		mesh_shader_ctx.priority = wi::jobsystem::Priority::Low;

		wi::jobsystem::Execute(mesh_shader_ctx, [](wi::jobsystem::JobArgs args) {
			LoadShader(ShaderStage::AS, shaders[ASTYPE_OBJECT], "objectAS.cso");
			LoadShader(ShaderStage::MS, shaders[MSTYPE_OBJECT_SIMPLE], "objectMS_simple.cso");

			PipelineStateDesc desc;
			desc.as = &shaders[ASTYPE_OBJECT];
			desc.ms = &shaders[MSTYPE_OBJECT_SIMPLE];
			desc.ps = &shaders[PSTYPE_OBJECT_SIMPLE]; // this is created in a different thread, so wait for the ctx before getting here
			desc.rs = &rasterizers[RSTYPE_WIRE];
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.dss = &depthStencils[DSSTYPE_DEFAULT];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			device->CreatePipelineState(&desc, &PSO_object_wire_mesh_shader);
		});

		wi::jobsystem::Execute(mesh_shader_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::MS, shaders[MSTYPE_OBJECT], "objectMS.cso"); });
		wi::jobsystem::Execute(mesh_shader_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::MS, shaders[MSTYPE_OBJECT_PREPASS], "objectMS_prepass.cso"); });
		wi::jobsystem::Execute(mesh_shader_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::MS, shaders[MSTYPE_OBJECT_PREPASS_ALPHATEST], "objectMS_prepass_alphatest.cso"); });

		wi::jobsystem::Execute(mesh_shader_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::MS, shaders[MSTYPE_SHADOW], "shadowMS.cso"); });
		wi::jobsystem::Execute(mesh_shader_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::MS, shaders[MSTYPE_SHADOW_ALPHATEST], "shadowMS_alphatest.cso"); });
		wi::jobsystem::Execute(mesh_shader_ctx, [](wi::jobsystem::JobArgs args) { LoadShader(ShaderStage::MS, shaders[MSTYPE_SHADOW_TRANSPARENT], "shadowMS_transparent.cso"); });
	}

	wi::jobsystem::Dispatch(ctx, MaterialComponent::SHADERTYPE_COUNT, 1, [](wi::jobsystem::JobArgs args) {

		LoadShader(
			ShaderStage::CS,
			shaders[CSTYPE_VISIBILITY_SURFACE_PERMUTATION_BEGIN + args.jobIndex],
			"visibility_surfaceCS.cso",
			ShaderModel::SM_6_0,
			MaterialComponent::shaderTypeDefines[args.jobIndex] // permutation defines
		);

		});

	wi::jobsystem::Dispatch(ctx, MaterialComponent::SHADERTYPE_COUNT, 1, [](wi::jobsystem::JobArgs args) {

		auto defines = MaterialComponent::shaderTypeDefines[args.jobIndex];
		defines.push_back("REDUCED");
		LoadShader(
			ShaderStage::CS,
			shaders[CSTYPE_VISIBILITY_SURFACE_REDUCED_PERMUTATION_BEGIN + args.jobIndex],
			"visibility_surfaceCS.cso",
			ShaderModel::SM_6_0,
			defines // permutation defines
		);

		});

	wi::jobsystem::Dispatch(ctx, MaterialComponent::SHADERTYPE_COUNT, 1, [](wi::jobsystem::JobArgs args) {

		LoadShader(
			ShaderStage::CS,
			shaders[CSTYPE_VISIBILITY_SHADE_PERMUTATION_BEGIN + args.jobIndex],
			"visibility_shadeCS.cso",
			ShaderModel::SM_6_0,
			MaterialComponent::shaderTypeDefines[args.jobIndex] // permutation defines
		);

		});

	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_OBJECT_SIMPLE];
		desc.ps = &shaders[PSTYPE_OBJECT_SIMPLE];
		desc.rs = &rasterizers[RSTYPE_WIRE];
		desc.bs = &blendStates[BSTYPE_OPAQUE];
		desc.dss = &depthStencils[DSSTYPE_DEFAULT];

		device->CreatePipelineState(&desc, &PSO_object_wire);

		desc.pt = PrimitiveTopology::PATCHLIST;
		desc.vs = &shaders[VSTYPE_OBJECT_SIMPLE_TESSELLATION];
		desc.hs = &shaders[HSTYPE_OBJECT_SIMPLE];
		desc.ds = &shaders[DSTYPE_OBJECT_SIMPLE];
		device->CreatePipelineState(&desc, &PSO_object_wire_tessellation);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_OCCLUDEE];
		desc.rs = &rasterizers[RSTYPE_OCCLUDEE];
		desc.bs = &blendStates[BSTYPE_COLORWRITEDISABLE];
		desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
		desc.pt = PrimitiveTopology::TRIANGLESTRIP;

		device->CreatePipelineState(&desc, &PSO_occlusionquery);
		});
	wi::jobsystem::Dispatch(ctx, RENDERPASS_COUNT, 1, [](wi::jobsystem::JobArgs args) {
		const bool impostorRequest =
			args.jobIndex != RENDERPASS_VOXELIZE &&
			args.jobIndex != RENDERPASS_SHADOW &&
			args.jobIndex != RENDERPASS_ENVMAPCAPTURE;
		if (!impostorRequest)
		{
			return;
		}

		PipelineStateDesc desc;
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_OPAQUE];
		desc.dss = &depthStencils[DSSTYPE_DEFAULT];
		desc.il = nullptr;

		switch (args.jobIndex)
		{
		case RENDERPASS_MAIN:
			desc.dss = &depthStencils[DSSTYPE_DEPTHREADEQUAL];
			desc.vs = &shaders[VSTYPE_IMPOSTOR];
			desc.ps = &shaders[PSTYPE_IMPOSTOR];
			break;
		case RENDERPASS_PREPASS:
			desc.vs = &shaders[VSTYPE_IMPOSTOR];
			desc.ps = &shaders[PSTYPE_IMPOSTOR_PREPASS];
			break;
		case RENDERPASS_PREPASS_DEPTHONLY:
			desc.vs = &shaders[VSTYPE_IMPOSTOR];
			desc.ps = &shaders[PSTYPE_IMPOSTOR_PREPASS_DEPTHONLY];
			break;
		default:
			desc.vs = &shaders[VSTYPE_IMPOSTOR];
			desc.ps = &shaders[PSTYPE_IMPOSTOR_PREPASS];
			break;
		}

		device->CreatePipelineState(&desc, &PSO_impostor[args.jobIndex]);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_IMPOSTOR];
		desc.ps = &shaders[PSTYPE_IMPOSTOR_SIMPLE];
		desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_OPAQUE];
		desc.dss = &depthStencils[DSSTYPE_DEFAULT];
		desc.il = nullptr;

		device->CreatePipelineState(&desc, &PSO_impostor_wire);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_OBJECT_COMMON];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_OPAQUE];
		desc.dss = &depthStencils[DSSTYPE_CAPTUREIMPOSTOR];

		desc.ps = &shaders[PSTYPE_CAPTUREIMPOSTOR];
		device->CreatePipelineState(&desc, &PSO_captureimpostor);
		});

	wi::jobsystem::Dispatch(ctx, LightComponent::LIGHTTYPE_COUNT, 1, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;

		// deferred lights:

		desc.pt = PrimitiveTopology::TRIANGLELIST;


		// light visualizers:
		if (args.jobIndex != LightComponent::DIRECTIONAL)
		{

			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.ps = &shaders[PSTYPE_LIGHTVISUALIZER];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			desc.il = nullptr;

			switch (args.jobIndex)
			{
			case LightComponent::POINT:
				desc.bs = &blendStates[BSTYPE_ADDITIVE];
				desc.vs = &shaders[VSTYPE_LIGHTVISUALIZER_POINTLIGHT];
				desc.rs = &rasterizers[RSTYPE_FRONT];
				desc.il = &inputLayouts[ILTYPE_POSITION];
				break;
			case LightComponent::SPOT:
				desc.bs = &blendStates[BSTYPE_ADDITIVE];
				desc.vs = &shaders[VSTYPE_LIGHTVISUALIZER_SPOTLIGHT];
				desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
				break;
			case LightComponent::RECTANGLE:
				desc.bs = &blendStates[BSTYPE_TRANSPARENT];
				desc.vs = &shaders[VSTYPE_LIGHTVISUALIZER_RECTLIGHT];
				desc.ps = &shaders[PSTYPE_LIGHTVISUALIZER_RECTLIGHT];
				desc.rs = &rasterizers[RSTYPE_FRONT];
				desc.pt = PrimitiveTopology::TRIANGLESTRIP;
				desc.dss = &depthStencils[DSSTYPE_DEFAULT];
				break;
			}

			device->CreatePipelineState(&desc, &PSO_lightvisualizer[args.jobIndex]);
		}


		// volumetric lights:
		if (args.jobIndex <= LightComponent::RECTANGLE)
		{
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.bs = &blendStates[BSTYPE_ADDITIVE];
			desc.rs = &rasterizers[RSTYPE_BACK];
			desc.pt = PrimitiveTopology::TRIANGLELIST;

			switch (args.jobIndex)
			{
			case LightComponent::DIRECTIONAL:
				desc.vs = &shaders[VSTYPE_VOLUMETRICLIGHT_DIRECTIONAL];
				desc.ps = &shaders[PSTYPE_VOLUMETRICLIGHT_DIRECTIONAL];
				break;
			case LightComponent::POINT:
				desc.vs = &shaders[VSTYPE_VOLUMETRICLIGHT_POINT];
				desc.ps = &shaders[PSTYPE_VOLUMETRICLIGHT_POINT];
				break;
			case LightComponent::SPOT:
				desc.vs = &shaders[VSTYPE_VOLUMETRICLIGHT_SPOT];
				desc.ps = &shaders[PSTYPE_VOLUMETRICLIGHT_SPOT];
				break;
			case LightComponent::RECTANGLE:
				desc.vs = &shaders[VSTYPE_VOLUMETRICLIGHT_RECTANGLE];
				desc.ps = &shaders[PSTYPE_VOLUMETRICLIGHT_RECTANGLE];
				desc.rs = &rasterizers[RSTYPE_FRONT];
				desc.pt = PrimitiveTopology::TRIANGLESTRIP;
				break;
			}

			device->CreatePipelineState(&desc, &PSO_volumetriclight[args.jobIndex]);
		}


		});
	wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) {
		LoadShader(ShaderStage::VS, shaders[VSTYPE_RENDERLIGHTMAP], "renderlightmapVS.cso");
		if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
		{
			LoadShader(ShaderStage::PS, shaders[PSTYPE_RENDERLIGHTMAP], "renderlightmapPS_rtapi.cso", ShaderModel::SM_6_5);
		}
		else
		{
			LoadShader(ShaderStage::PS, shaders[PSTYPE_RENDERLIGHTMAP], "renderlightmapPS.cso");
		}
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_RENDERLIGHTMAP];
		desc.ps = &shaders[PSTYPE_RENDERLIGHTMAP];
		desc.rs = &rasterizers[RSTYPE_LIGHTMAP];
		desc.bs = &blendStates[BSTYPE_TRANSPARENT];
		desc.dss = &depthStencils[DSSTYPE_DEFAULT]; // Note: depth is used to disallow overlapped pixel/primitive writes with conservative rasterization!

		device->CreatePipelineState(&desc, &PSO_renderlightmap);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_PAINTDECAL];
		desc.ps = &shaders[PSTYPE_PAINTDECAL];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_TRANSPARENT];
		desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];

		RenderPassInfo renderpass_info;
		renderpass_info.rt_count = 1;
		renderpass_info.rt_formats[0] = Format::R8G8B8A8_UNORM;

		device->CreatePipelineState(&desc, &PSO_paintdecal, &renderpass_info);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_POSTPROCESS];
		desc.ps = &shaders[PSTYPE_DOWNSAMPLEDEPTHBUFFER];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_OPAQUE];
		desc.dss = &depthStencils[DSSTYPE_WRITEONLY];

		device->CreatePipelineState(&desc, &PSO_downsampledepthbuffer);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_POSTPROCESS];
		desc.ps = &shaders[PSTYPE_POSTPROCESS_UPSAMPLE_BILATERAL];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_PREMULTIPLIED];
		desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];

		device->CreatePipelineState(&desc, &PSO_upsample_bilateral);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_POSTPROCESS];
		desc.ps = &shaders[PSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_UPSAMPLE];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_PREMULTIPLIED];
		desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];

		device->CreatePipelineState(&desc, &PSO_volumetricclouds_upsample);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_POSTPROCESS];
		desc.ps = &shaders[PSTYPE_POSTPROCESS_OUTLINE];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.bs = &blendStates[BSTYPE_TRANSPARENT];
		desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];

		device->CreatePipelineState(&desc, &PSO_outline);
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;

		desc.vs = &shaders[VSTYPE_SCREEN];
		desc.ps = &shaders[PSTYPE_COPY_DEPTH];
		desc.bs = &blendStates[BSTYPE_OPAQUE];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.dss = &depthStencils[DSSTYPE_WRITEONLY];
		device->CreatePipelineState(&desc, &PSO_copyDepth);

		//GGMAX delayed shadow cascades: scissored fullscreen draw that "clears" a
		//shadow atlas rect from inside the renderpass (screenVS emits z=0 =
		//reversed-Z far; PS outputs the transparent atlas clear value).
		LoadShader(ShaderStage::PS, shadowClearPS_GG, "shadowClearPS.cso");
		desc.ps = &shadowClearPS_GG;
		device->CreatePipelineState(&desc, &PSO_shadowClear_GG);
		desc.ps = &shaders[PSTYPE_COPY_DEPTH];

		desc.ps = &shaders[PSTYPE_COPY_STENCIL_BIT];
		for (int i = 0; i < 8; ++i)
		{
			desc.dss = &depthStencils[DSSTYPE_COPY_STENCIL_BIT_0 + i];
			device->CreatePipelineState(&desc, &PSO_copyStencilBit[i]);
		}

		desc.ps = &shaders[PSTYPE_COPY_STENCIL_BIT_MSAA];
		for (int i = 0; i < 8; ++i)
		{
			desc.dss = &depthStencils[DSSTYPE_COPY_STENCIL_BIT_0 + i];
			device->CreatePipelineState(&desc, &PSO_copyStencilBit_MSAA[i]);
		}

		desc.ps = &shaders[PSTYPE_EXTRACT_STENCIL_BIT];
		for (int i = 0; i < 8; ++i)
		{
			desc.dss = &depthStencils[DSSTYPE_EXTRACT_STENCIL_BIT_0 + i];
			device->CreatePipelineState(&desc, &PSO_extractStencilBit[i]);
		}
		});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;

		desc.vs = &shaders[VSTYPE_SCREEN];
		desc.ps = &shaders[PSTYPE_WAVE_EFFECT];
		desc.bs = &blendStates[BSTYPE_PREMULTIPLIED];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
		device->CreatePipelineState(&desc, &PSO_waveeffect);
	});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;

		desc.vs = &shaders[VSTYPE_SCREEN];
		desc.ps = &shaders[PSTYPE_POSTPROCESS_MESH_BLEND];
		desc.bs = &blendStates[BSTYPE_TRANSPARENT];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
		device->CreatePipelineState(&desc, &PSO_mesh_blend_resolve);
	});
	wi::jobsystem::Execute(ctx, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.vs = &shaders[VSTYPE_LENSFLARE];
		desc.ps = &shaders[PSTYPE_LENSFLARE];
		desc.bs = &blendStates[BSTYPE_ADDITIVE];
		desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
		desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
		desc.pt = PrimitiveTopology::TRIANGLESTRIP;

		device->CreatePipelineState(&desc, &PSO_lensflare);
		});
	wi::jobsystem::Dispatch(ctx, SKYRENDERING_COUNT, 1, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;
		desc.rs = &rasterizers[RSTYPE_SKY];
		desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];

		switch (args.jobIndex)
		{
		case SKYRENDERING_STATIC:
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.vs = &shaders[VSTYPE_SKY];
			desc.ps = &shaders[PSTYPE_SKY_STATIC];
			break;
		case SKYRENDERING_DYNAMIC:
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.vs = &shaders[VSTYPE_SKY];
			desc.ps = &shaders[PSTYPE_SKY_DYNAMIC];
			break;
		case SKYRENDERING_SUN:
			desc.bs = &blendStates[BSTYPE_ADDITIVE];
			desc.vs = &shaders[VSTYPE_SKY];
			desc.ps = &shaders[PSTYPE_SUN];
			break;
		case SKYRENDERING_ENVMAPCAPTURE_STATIC:
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.vs = &shaders[VSTYPE_ENVMAP_SKY];
			desc.ps = &shaders[PSTYPE_ENVMAP_SKY_STATIC];
			break;
		case SKYRENDERING_ENVMAPCAPTURE_DYNAMIC:
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.vs = &shaders[VSTYPE_ENVMAP_SKY];
			desc.ps = &shaders[PSTYPE_ENVMAP_SKY_DYNAMIC];
			break;
		}

		device->CreatePipelineState(&desc, &PSO_sky[args.jobIndex]);
		});
	wi::jobsystem::Dispatch(ctx, DEBUGRENDERING_COUNT, 1, [](wi::jobsystem::JobArgs args) {
		PipelineStateDesc desc;

		switch (args.jobIndex)
		{
		case DEBUGRENDERING_ENVPROBE:
			desc.vs = &shaders[VSTYPE_SPHERE];
			desc.ps = &shaders[PSTYPE_CUBEMAP];
			desc.dss = &depthStencils[DSSTYPE_DEFAULT];
			desc.rs = &rasterizers[RSTYPE_FRONT];
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_DDGI:
			desc.vs = &shaders[VSTYPE_DDGI_DEBUG];
			desc.ps = &shaders[PSTYPE_DDGI_DEBUG];
			desc.dss = &depthStencils[DSSTYPE_DEFAULT];
			desc.rs = &rasterizers[RSTYPE_FRONT];
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_GRID:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::LINELIST;
			break;
		case DEBUGRENDERING_CUBE:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::LINELIST;
			break;
		case DEBUGRENDERING_CUBE_DEPTH:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::LINELIST;
			break;
		case DEBUGRENDERING_LINES:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::LINELIST;
			break;
		case DEBUGRENDERING_LINES_DEPTH:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::LINELIST;
			break;
		case DEBUGRENDERING_TRIANGLE_SOLID:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_TRIANGLE_WIREFRAME:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_TRIANGLE_SOLID_DEPTH:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_TRIANGLE_WIREFRAME_DEPTH:
			desc.vs = &shaders[VSTYPE_VERTEXCOLOR];
			desc.ps = &shaders[PSTYPE_VERTEXCOLOR];
			desc.il = &inputLayouts[ILTYPE_VERTEXCOLOR];
			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_EMITTER:
			desc.vs = &shaders[VSTYPE_OBJECT_DEBUG];
			desc.ps = &shaders[PSTYPE_OBJECT_DEBUG];
			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.rs = &rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH];
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_PAINTRADIUS:
			desc.vs = &shaders[VSTYPE_OBJECT_SIMPLE];
			desc.ps = &shaders[PSTYPE_OBJECT_PAINTRADIUS];
			desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
			desc.rs = &rasterizers[RSTYPE_FRONT];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_VOXEL:
			desc.vs = &shaders[VSTYPE_VOXEL];
			desc.ps = &shaders[PSTYPE_VOXEL];
			desc.gs = &shaders[GSTYPE_VOXEL];
			desc.dss = &depthStencils[DSSTYPE_DEFAULT];
			desc.rs = &rasterizers[RSTYPE_BACK];
			desc.bs = &blendStates[BSTYPE_OPAQUE];
			desc.pt = PrimitiveTopology::POINTLIST;
			break;
		case DEBUGRENDERING_FORCEFIELD_POINT:
			desc.vs = &shaders[VSTYPE_FORCEFIELDVISUALIZER_POINT];
			desc.ps = &shaders[PSTYPE_FORCEFIELDVISUALIZER];
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.rs = &rasterizers[RSTYPE_BACK];
			desc.bs = &blendStates[BSTYPE_ADDITIVE];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		case DEBUGRENDERING_FORCEFIELD_PLANE:
			desc.vs = &shaders[VSTYPE_FORCEFIELDVISUALIZER_PLANE];
			desc.ps = &shaders[PSTYPE_FORCEFIELDVISUALIZER];
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.rs = &rasterizers[RSTYPE_FRONT];
			desc.bs = &blendStates[BSTYPE_ADDITIVE];
			desc.pt = PrimitiveTopology::TRIANGLESTRIP;
			break;
		case DEBUGRENDERING_RAYTRACE_BVH:
			desc.vs = &shaders[VSTYPE_RAYTRACE_SCREEN];
			desc.ps = &shaders[PSTYPE_RAYTRACE_DEBUGBVH];
			desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
			desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
			desc.bs = &blendStates[BSTYPE_TRANSPARENT];
			desc.pt = PrimitiveTopology::TRIANGLELIST;
			break;
		}

		device->CreatePipelineState(&desc, &PSO_debug[args.jobIndex]);
		});

#ifdef RTREFLECTION_WITH_RAYTRACING_PIPELINE
	if(device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
	{
		wi::jobsystem::Execute(raytracing_ctx, [](wi::jobsystem::JobArgs args) {

			bool success = LoadShader(ShaderStage::LIB, shaders[RTTYPE_RTREFLECTION], "rtreflectionLIB.cso");
			assert(success);

			RaytracingPipelineStateDesc rtdesc;
			rtdesc.shader_libraries.emplace_back();
			rtdesc.shader_libraries.back().shader = &shaders[RTTYPE_RTREFLECTION];
			rtdesc.shader_libraries.back().function_name = "RTReflection_Raygen";
			rtdesc.shader_libraries.back().type = ShaderLibrary::Type::RAYGENERATION;

			rtdesc.shader_libraries.emplace_back();
			rtdesc.shader_libraries.back().shader = &shaders[RTTYPE_RTREFLECTION];
			rtdesc.shader_libraries.back().function_name = "RTReflection_ClosestHit";
			rtdesc.shader_libraries.back().type = ShaderLibrary::Type::CLOSESTHIT;

			rtdesc.shader_libraries.emplace_back();
			rtdesc.shader_libraries.back().shader = &shaders[RTTYPE_RTREFLECTION];
			rtdesc.shader_libraries.back().function_name = "RTReflection_AnyHit";
			rtdesc.shader_libraries.back().type = ShaderLibrary::Type::ANYHIT;

			rtdesc.shader_libraries.emplace_back();
			rtdesc.shader_libraries.back().shader = &shaders[RTTYPE_RTREFLECTION];
			rtdesc.shader_libraries.back().function_name = "RTReflection_Miss";
			rtdesc.shader_libraries.back().type = ShaderLibrary::Type::MISS;

			rtdesc.hit_groups.emplace_back();
			rtdesc.hit_groups.back().type = ShaderHitGroup::Type::GENERAL;
			rtdesc.hit_groups.back().name = "RTReflection_Raygen";
			rtdesc.hit_groups.back().general_shader = 0;

			rtdesc.hit_groups.emplace_back();
			rtdesc.hit_groups.back().type = ShaderHitGroup::Type::GENERAL;
			rtdesc.hit_groups.back().name = "RTReflection_Miss";
			rtdesc.hit_groups.back().general_shader = 3;

			rtdesc.hit_groups.emplace_back();
			rtdesc.hit_groups.back().type = ShaderHitGroup::Type::TRIANGLES;
			rtdesc.hit_groups.back().name = "RTReflection_Hitgroup";
			rtdesc.hit_groups.back().closest_hit_shader = 1;
			rtdesc.hit_groups.back().any_hit_shader = 2;

			rtdesc.max_trace_recursion_depth = 1;
			rtdesc.max_payload_size_in_bytes = sizeof(float4);
			rtdesc.max_attribute_size_in_bytes = sizeof(float2); // bary
			success = device->CreateRaytracingPipelineState(&rtdesc, &RTPSO_reflection);


		});
	};
#endif // RTREFLECTION_WITH_RAYTRACING_PIPELINE

	// Clear custom shaders (Custom shaders coming from user will need to be handled by the user in case of shader reload):
	customShaders.clear();
	{
		std::scoped_lock gg_lock(gg_customps_locker); // GGMAX BR-0027: pipelines derived from the custom shaders just cleared
		gg_customps_psos.clear();
	}

	// Hologram sample shader will be registered as custom shader:
	//	It's best to register all custom shaders from the same thread, so under here
	//	or after engine has been completely initialized
	//	This is because RegisterCustomShader() will give out IDs in increasing order
	//	and you can keep the order stable by ensuring they are registered in order.
	{
		SHADERTYPE realVS = GetVSTYPE(RENDERPASS_MAIN, false, false, true);

		PipelineStateDesc desc;
		desc.vs = &shaders[realVS];
		desc.ps = &shaders[PSTYPE_OBJECT_HOLOGRAM];

		desc.bs = &blendStates[BSTYPE_ADDITIVE];
		desc.rs = &rasterizers[RSTYPE_FRONT];
		desc.dss = &depthStencils[DSSTYPE_HOLOGRAM];
		desc.pt = PrimitiveTopology::TRIANGLELIST;

		PipelineState pso;
		device->CreatePipelineState(&desc, &pso);

		CustomShader customShader;
		customShader.name = "Hologram";
		customShader.filterMask = FILTER_TRANSPARENT;
		customShader.pso[RENDERPASS_MAIN] = pso;
		RegisterCustomShader(customShader);
	}

	wi::jobsystem::Wait(ctx);


	// default objectshaders:
	//	We don't wait for these here, because then it can slow down the init time a lot
	//	We compile PipelineStates on backround threads, but we will add them to be useable by GetObjectPSO on the main thread (wi::eventhandler::EVENT_THREAD_SAFE_POINT)
	//	The RenderMeshes that uses these pipeline states will be checking the PipelineState.IsValid() and skip draws if the pipeline is not yet valid
	wi::jobsystem::Wait(object_pso_job_ctx);
	object_pso_job_ctx.priority = wi::jobsystem::Priority::Low;
	for (uint32_t renderPass = 0; renderPass < RENDERPASS_COUNT; ++renderPass)
	{
		// GGMAX 1.80 (Tier A5): skip whole renderpasses whose feature is off. VXGI is the case
		// that matters — RENDERPASS_VOXELIZE is one of seven passes, so its object pipelines are
		// ~1/7 of the set, and MAX never turns VXGI on. Gated on the live flag rather than a
		// hardcoded assumption, and LoadShaders re-runs on shader reload, so enabling VXGI and
		// reloading shaders brings the pipelines back.
		if (gg_pso_trim && renderPass == RENDERPASS_VOXELIZE && !VXGI_ENABLED)
			continue;
		for (uint32_t shaderType = 0; shaderType < MaterialComponent::SHADERTYPE_COUNT; ++shaderType)
		{
			// GGMAX 1.77: every object PSO here is created WITH a renderpass_info, which means the
			// DX12 backend builds a real ID3D12PipelineState immediately — driver-side video memory
			// the resource census cannot see, and measured at ~1.4 GB across ~14k pipelines. Two of
			// the permutation axes produce pipelines that GetObjectPSO can never select:
			//
			//  * mesh_shader was gated on the GPU CAPABILITY, but selection uses IsMeshShaderAllowed()
			//    (MESH_SHADER_ALLOWED, which MAX never turns on). On any mesh-shader-capable card that
			//    built a complete second set of object pipelines that nothing could ever bind.
			//  * cullMode ran 0..3, but ObjectRenderingVariant::cullmode is filled only from
			//    CullMode NONE/FRONT/BACK (0..2) — the fourth value is unreachable by lookup, and its
			//    rasterizer state is a duplicate of BACK anyway.
			//
			// Gate both on what can actually be selected. gg_pso_trim exists purely as a revert switch.
			const uint32_t mesh_shader_max =
				((!gg_pso_trim || MESH_SHADER_ALLOWED) && device->CheckCapability(GraphicsDeviceCapability::MESH_SHADER)) ? 1u : 0u;
			for (uint32_t mesh_shader = 0; mesh_shader <= mesh_shader_max; ++mesh_shader)
			{
				wi::jobsystem::Execute(object_pso_job_ctx, [=](wi::jobsystem::JobArgs args) {
					for (uint32_t blendMode = 0; blendMode < BLENDMODE_COUNT; ++blendMode)
					{
						for (uint32_t cullMode = 0; cullMode <= (gg_pso_trim ? 2u : 3u); ++cullMode)
						{
							// GGMAX 1.80 (Tier A5): tessellation variants only exist for MAIN /
							// PREPASS / PREPASS_DEPTHONLY, but MAX disables tessellation outright
							// (master_part1.cpp: "Tessellation dont work like this it has to be
							// set per mesh, so have never worked") — so RenderMeshes can never set
							// variant.bits.tessellation and half of those pipelines are unreachable.
							// Gated on the live flag; the game now sets it before LoadShaders runs.
							const uint32_t tessellation_max = (gg_pso_trim && !tessellationEnabled) ? 0u : 1u;
							for (uint32_t tessellation = 0; tessellation <= tessellation_max; ++tessellation)
							{
								if (tessellation && renderPass > RENDERPASS_PREPASS_DEPTHONLY)
									continue;
								for (uint32_t alphatest = 0; alphatest <= 1; ++alphatest)
								{
									const bool transparency = blendMode != BLENDMODE_OPAQUE;
									// GGMAX 2.09: transparents have no Z-prepass pipeline upstream — with one
									// exception, the weapon carve. RenderPath3D issues a second PREPASS
									// DrawScene for GG_FORCEDEPTH materials (see the comment there), because
									// the weapon is a SOLID object that merely has to live in the transparent
									// pass. Note the prepass VS/PS ignore `transparency` entirely
									// (GetVSTYPE/GetPSTYPE), so this reuses the ordinary prepass shaders.
									const bool gg_prepass_carve = (renderPass == RENDERPASS_PREPASS) && transparency;
									if ((renderPass == RENDERPASS_PREPASS || renderPass == RENDERPASS_PREPASS_DEPTHONLY)
										&& transparency && !gg_prepass_carve)
										continue;

									// GGMAX 2.08/2.09 (DX11 depth-behaviour parity): the extra permutations are built
									// only where RenderMeshes can ask for them — the MAIN colour pass, a transparent
									// blend mode, and the two single-face cull modes the double-sided pair uses
									// (BACK = front faces, FRONT = back faces). That gate has to match the selection
									// code exactly: GetObjectPSO indexes an unordered_map with operator[], so asking
									// for a permutation that was never built would INSERT from a render thread.
									// Body deliberately not re-indented: this file merges from upstream and a
									// 100-line whitespace change would bury the real diff.
									uint32_t gg_depthmodes[3] = { GGDEPTHMODE_STOCK, 0, 0 };
									int gg_depthmode_count = 1;
									if (gg_prepass_carve)
									{
										// The ONLY transparent prepass pipeline that exists is the carve, and
										// only for cull FRONT (back faces), matching DX11's use of the
										// FORCEDEPTH BACKSIDE pipeline in its prepass. No STOCK entry — a
										// stock transparent prepass pipeline must stay unbuildable so nothing
										// can accidentally select one.
										if (cullMode != (uint32_t)CullMode::FRONT)
											continue;
										gg_depthmodes[0] = GGDEPTHMODE_FORCEDEPTH;
									}
									else if (renderPass == RENDERPASS_MAIN && transparency)
									{
										// 2.08 hair/leaves asks for BOTH single-face cull modes (front pass
										// and back pass are both no-depth-write).
										if (cullMode == (uint32_t)CullMode::BACK || cullMode == (uint32_t)CullMode::FRONT)
											gg_depthmodes[gg_depthmode_count++] = GGDEPTHMODE_NODEPTHWRITE;
										// 2.09 weapon carve asks for cull FRONT only — both the prepass stamp
										// and the main-pass back-face colour fill draw back faces; the
										// visible front-face draw uses GGDEPTHMODE_STOCK. Building the BACK
										// half too would be pipelines nothing can ever select.
										// Selection sites: search GGDEPTHMODE_FORCEDEPTH in RenderMeshes.
										if (cullMode == (uint32_t)CullMode::FRONT)
											gg_depthmodes[gg_depthmode_count++] = GGDEPTHMODE_FORCEDEPTH_FILL;
									}
									for (int gg_dm_i = 0; gg_dm_i < gg_depthmode_count; ++gg_dm_i)
									{
									const uint32_t gg_depthmode = gg_depthmodes[gg_dm_i];

									PipelineStateDesc desc;

									if (mesh_shader)
									{
										if (tessellation)
											continue;
										SHADERTYPE realAS = GetASTYPE((RENDERPASS)renderPass, tessellation, alphatest, transparency, mesh_shader);
										SHADERTYPE realMS = GetMSTYPE((RENDERPASS)renderPass, tessellation, alphatest, transparency, mesh_shader);
										if (realMS == SHADERTYPE_COUNT)
											continue;
										desc.as = realAS < SHADERTYPE_COUNT ? &shaders[realAS] : nullptr;
										desc.ms = realMS < SHADERTYPE_COUNT ? &shaders[realMS] : nullptr;
									}
									else
									{
										SHADERTYPE realVS = GetVSTYPE((RENDERPASS)renderPass, tessellation, alphatest, transparency);
										SHADERTYPE realHS = GetHSTYPE((RENDERPASS)renderPass, tessellation, alphatest);
										SHADERTYPE realDS = GetDSTYPE((RENDERPASS)renderPass, tessellation, alphatest);
										SHADERTYPE realGS = GetGSTYPE((RENDERPASS)renderPass, alphatest, transparency);

										if (tessellation && (realHS == SHADERTYPE_COUNT || realDS == SHADERTYPE_COUNT))
											continue;

										desc.vs = realVS < SHADERTYPE_COUNT ? &shaders[realVS] : nullptr;
										desc.hs = realHS < SHADERTYPE_COUNT ? &shaders[realHS] : nullptr;
										desc.ds = realDS < SHADERTYPE_COUNT ? &shaders[realDS] : nullptr;
										desc.gs = realGS < SHADERTYPE_COUNT ? &shaders[realGS] : nullptr;
									}

									SHADERTYPE realPS = GetPSTYPE((RENDERPASS)renderPass, alphatest, transparency, (MaterialComponent::SHADERTYPE)shaderType);
									// GGMAX 3.185: the pipelines below on DSSTYPE_DEPTHREAD. Not hair (NODEPTHWRITE): it writes stencil, which a cutout must not
									if (renderPass == RENDERPASS_MAIN && transparency
										&& (gg_depthmode == GGDEPTHMODE_FORCEDEPTH_FILL || (gg_depthmode == GGDEPTHMODE_STOCK && blendMode == BLENDMODE_ADDITIVE)))
									{
										realPS = SHADERTYPE(PSTYPE_OBJECT_GG_TRANSPARENT_EARLY_BEGIN + shaderType);
									}
									desc.ps = realPS < SHADERTYPE_COUNT ? &shaders[realPS] : nullptr;

									switch (blendMode)
									{
									case BLENDMODE_OPAQUE:
										desc.bs = &blendStates[BSTYPE_OPAQUE];
										break;
									case BLENDMODE_ALPHA:
										desc.bs = &blendStates[BSTYPE_TRANSPARENT];
										break;
									case BLENDMODE_ADDITIVE:
										desc.bs = &blendStates[BSTYPE_ADDITIVE];
										break;
									case BLENDMODE_PREMULTIPLIED:
										desc.bs = &blendStates[BSTYPE_PREMULTIPLIED];
										break;
									case BLENDMODE_MULTIPLY:
										desc.bs = &blendStates[BSTYPE_MULTIPLY];
										break;
									case BLENDMODE_INVERSE:
										desc.bs = &blendStates[BSTYPE_INVERSE];
										break;
									default:
										assert(0);
										break;
									}

									// GGMAX 2.09: the DX11 FORCEDEPTH pass passed bs = nullptr, i.e. the device
									// default — blending OFF, full colour write. BSTYPE_OPAQUE is that state.
									// Colour write is left ON deliberately rather than using
									// BSTYPE_COLORWRITEDISABLE: on a weapon mesh with open geometry, DX11 showed
									// the shaded back face there, and this is a parity fix.
									if (gg_depthmode == GGDEPTHMODE_FORCEDEPTH || gg_depthmode == GGDEPTHMODE_FORCEDEPTH_FILL)
									{
										desc.bs = &blendStates[BSTYPE_OPAQUE];
									}

									switch (renderPass)
									{
									case RENDERPASS_SHADOW:
										desc.bs = &blendStates[transparency ? BSTYPE_TRANSPARENTSHADOW : BSTYPE_COLORWRITEDISABLE];
										break;
									case RENDERPASS_RAINBLOCKER:
										desc.bs = &blendStates[BSTYPE_COLORWRITEDISABLE];
										break;
									default:
										break;
									}

									switch (renderPass)
									{
									case RENDERPASS_SHADOW:
										desc.dss = &depthStencils[transparency ? DSSTYPE_DEPTHREAD : DSSTYPE_SHADOW];
										break;
									case RENDERPASS_MAIN:
										// GGMAX 2.09: the carve modes come first — their unconditional ALWAYS
										// compare is the point, so they must beat the ADDITIVE case below.
										if (gg_depthmode == GGDEPTHMODE_FORCEDEPTH_FILL)
										{
											// Back-face colour fill: depth READ, no write, GREATER_EQUAL.
											//
											// It must be depth-TESTED, not ALWAYS. DX11's equivalent was
											// ALWAYS and got away with it only because its fill ran in a
											// pass before ANY front faces drew; here the fill is adjacent
											// to the front draw per subset, so ALWAYS let the gun's back
											// faces paint straight over the glove — measured, the same
											// ordering fault as the earlier depth-stamp version, moved
											// from depth to colour. GREATER_EQUAL still fills the pixels
											// that need it: the prepass stamped this exact back-face
											// depth, so the test is an equality hit.
											desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
										}
										else if (gg_depthmode == GGDEPTHMODE_FORCEDEPTH)
										{
											// depth write ALL + compare ALWAYS + stencil off: stamp the
											// surface unconditionally over whatever the opaque pass left.
											desc.dss = &depthStencils[DSSTYPE_WRITEONLY];
										}
										else if (blendMode == BLENDMODE_ADDITIVE)
										{
											desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
										}
										else if (gg_depthmode == GGDEPTHMODE_NODEPTHWRITE)
										{
											// GGMAX 2.08: hair/leaf parity — see gg_transparent_doublesided_nodepthwrite
											desc.dss = &depthStencils[DSSTYPE_TRANSPARENT_NODEPTHWRITE];
										}
										else
										{
											desc.dss = &depthStencils[transparency ? DSSTYPE_TRANSPARENT : DSSTYPE_DEPTHREADEQUAL];
										}
										break;
									case RENDERPASS_ENVMAPCAPTURE:
										desc.dss = &depthStencils[DSSTYPE_ENVMAP];
										break;
									case RENDERPASS_VOXELIZE:
										desc.dss = &depthStencils[DSSTYPE_DEPTHDISABLED];
										break;
									case RENDERPASS_RAINBLOCKER:
										desc.dss = &depthStencils[DSSTYPE_DEFAULT];
										break;
									default:
										// GGMAX 2.09: RENDERPASS_PREPASS lands here. The carve stamps with
										// compare ALWAYS in the prepass too — exactly as DX11 did, which used
										// its FORCEDEPTH (DSSTYPE_WRITEONLY) pipeline for the prepass draw.
										if (gg_depthmode == GGDEPTHMODE_FORCEDEPTH)
										{
											desc.dss = &depthStencils[DSSTYPE_WRITEONLY];
										}
										else if (blendMode == BLENDMODE_ADDITIVE)
										{
											desc.dss = &depthStencils[DSSTYPE_DEPTHREAD];
										}
										else
										{
											desc.dss = &depthStencils[DSSTYPE_DEFAULT];
										}
										break;
									}

									switch (renderPass)
									{
									case RENDERPASS_SHADOW:
										desc.rs = &rasterizers[cullMode == (int)CullMode::NONE ? RSTYPE_SHADOW_DOUBLESIDED : RSTYPE_SHADOW];
										break;
									case RENDERPASS_VOXELIZE:
										desc.rs = &rasterizers[RSTYPE_VOXELIZE];
										break;
									default:
										switch ((CullMode)cullMode)
										{
										default:
										case CullMode::BACK:
											desc.rs = &rasterizers[RSTYPE_FRONT];
											break;
										case CullMode::NONE:
											desc.rs = &rasterizers[RSTYPE_DOUBLESIDED];
											break;
										case CullMode::FRONT:
											desc.rs = &rasterizers[RSTYPE_BACK];
											break;
										}
										break;
									}

									if (tessellation)
									{
										desc.pt = PrimitiveTopology::PATCHLIST;
									}
									else
									{
										desc.pt = PrimitiveTopology::TRIANGLELIST;
									}

									wi::jobsystem::Wait(objectps_ctx);
									if (mesh_shader)
									{
										wi::jobsystem::Wait(mesh_shader_ctx);
									}

									if (wi::jobsystem::IsShuttingDown())
										return;

									ObjectRenderingVariant variant = {};
									variant.bits.renderpass = renderPass;
									variant.bits.shadertype = shaderType;
									variant.bits.blendmode = blendMode;
									variant.bits.cullmode = cullMode;
									variant.bits.tessellation = tessellation;
									variant.bits.alphatest = alphatest;
									variant.bits.sample_count = 1;
									variant.bits.mesh_shader = mesh_shader;
									variant.bits.ggdepthmode = gg_depthmode; // GGMAX 2.09

									switch (renderPass)
									{
									case RENDERPASS_MAIN:
									case RENDERPASS_PREPASS:
									case RENDERPASS_PREPASS_DEPTHONLY:
									{
										RenderPassInfo renderpass_info;
										if (renderPass == RENDERPASS_PREPASS_DEPTHONLY)
										{
											renderpass_info.rt_count = 0;
											renderpass_info.rt_formats[0] = Format::UNKNOWN;
										}
										else
										{
											renderpass_info.rt_count = 1;
											renderpass_info.rt_formats[0] = renderPass == RENDERPASS_MAIN ? format_rendertarget_main : format_idbuffer;
										}
										renderpass_info.ds_format = format_depthbuffer_main;
										const uint32_t msaa_support[] = { 1,2,4,8 };
										for (uint32_t msaa : msaa_support)
										{
											variant.bits.sample_count = msaa;
											renderpass_info.sample_count = msaa;
											PipelineState pso;
											device->CreatePipelineState(&desc, &pso, gg_pso_lazy_object ? nullptr : &renderpass_info);
											wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
												SetObjectPSO(variant, pso);
												});
										}
									}
									break;

									case RENDERPASS_ENVMAPCAPTURE:
									{
										RenderPassInfo renderpass_info;
										renderpass_info.rt_count = 1;
										renderpass_info.rt_formats[0] = format_rendertarget_envprobe;
										renderpass_info.ds_format = format_depthbuffer_envprobe;
										const uint32_t msaa_support[] = { 1,8 };
										for (uint32_t msaa : msaa_support)
										{
											variant.bits.sample_count = msaa;
											renderpass_info.sample_count = msaa;
											PipelineState pso;
											device->CreatePipelineState(&desc, &pso, gg_pso_lazy_object ? nullptr : &renderpass_info);
											wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
												SetObjectPSO(variant, pso);
												});
										}
									}
									break;

									case RENDERPASS_SHADOW:
									{
										RenderPassInfo renderpass_info;
										// GGMAX 1.78: with the transparent shadow atlas dropped the shadow pass is
										// depth-only, and a PSO baked for 1 render target would not match it. This is
										// the ONLY shadow-pass PSO that bakes a renderpass_info — hair, emitters,
										// impostors and PSO_shadowClear_GG all use the deferred two-argument
										// CreatePipelineState, which resolves against the live pass at bind time.
										// Because this is latched at LoadShaders, flipping gg_transparent_shadows at
										// runtime only changes the DRAWS; the pass structure needs a restart.
										renderpass_info.rt_count = gg_transparent_shadows ? 1 : 0;
										renderpass_info.rt_formats[0] = gg_transparent_shadows ? format_rendertarget_shadowmap : Format::UNKNOWN;
										renderpass_info.ds_format = format_depthbuffer_shadowmap;
										PipelineState pso;
										device->CreatePipelineState(&desc, &pso, gg_pso_lazy_object ? nullptr : &renderpass_info);
										wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
											SetObjectPSO(variant, pso);
											});

										// GGMAX BR-0040: the same pipeline with ONLY the rasterizer swapped for the low sun
										// shadow resolutions (see SetUpStates). Always deferred: compiled synchronously at their
										// first bind (a one-time hitch when the sun is first drawn at 512/256/128). RenderMeshes
										// falls back to the stock variant when one was never registered (a refused create), so
										// they can never drop a shadow caster. GG terrain/trees/grass draw with their own states.
										if (desc.rs == &rasterizers[RSTYPE_SHADOW] || desc.rs == &rasterizers[RSTYPE_SHADOW_DOUBLESIDED])
										{
											const bool gg_ds = desc.rs == &rasterizers[RSTYPE_SHADOW_DOUBLESIDED];
											for (uint32_t gg_lvl = 1; gg_lvl <= 5; ++gg_lvl) // BR-0063 round 5: + 4..5 = STRONG (-8 / -16)
											{
												PipelineStateDesc lowdesc = desc;
												lowdesc.rs = &rasterizers[(gg_ds ? RSTYPE_SHADOW_DOUBLESIDED_GG_LOWRES_1 : RSTYPE_SHADOW_GG_LOWRES_1) + gg_lvl - 1];
												ObjectRenderingVariant lowvariant = variant;
												lowvariant.bits.ggshadowbias = gg_lvl;
												PipelineState lowpso;
												if (!device->CreatePipelineState(&lowdesc, &lowpso))
													continue;
												wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
													SetObjectPSO(lowvariant, lowpso);
													});
											}
											// GGMAX BR-0062: the LOCAL light twins - stock and the three low-res biases, each with
											// depth clip ON (see SetUpStates). Level 0 is built the way the stock pipeline is; the
											// low-res ones are deferred like their BR-0040 siblings. RenderMeshes falls back to the
											// depth-clip-off pipeline while a twin is missing, so they can never drop a caster.
											for (uint32_t gg_lvl = 0; gg_lvl <= 5; ++gg_lvl) // BR-0063 round 5: + 4..5 = STRONG
											{
												PipelineStateDesc clipdesc = desc;
												clipdesc.rs = &rasterizers[(gg_ds ? RSTYPE_SHADOW_DOUBLESIDED_GG_LOCALCLIP : RSTYPE_SHADOW_GG_LOCALCLIP) + gg_lvl];
												ObjectRenderingVariant clipvariant = variant;
												clipvariant.bits.ggshadowbias = gg_lvl;
												clipvariant.bits.gglocalclip = 1;
												PipelineState clippso;
												const bool clipok = gg_lvl == 0
													? device->CreatePipelineState(&clipdesc, &clippso, gg_pso_lazy_object ? nullptr : &renderpass_info)
													: device->CreatePipelineState(&clipdesc, &clippso);
												if (!clipok)
													continue;
												wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
													SetObjectPSO(clipvariant, clippso);
													});
											}
										}
									}
									break;

									case RENDERPASS_RAINBLOCKER:
									{
										RenderPassInfo renderpass_info;
										renderpass_info.rt_count = 0;
										renderpass_info.ds_format = format_depthbuffer_shadowmap;
										PipelineState pso;
										device->CreatePipelineState(&desc, &pso, gg_pso_lazy_object ? nullptr : &renderpass_info);
										wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
											SetObjectPSO(variant, pso);
											});
									}
									break;

									default:
										PipelineState pso;
										device->CreatePipelineState(&desc, &pso);
										wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
											SetObjectPSO(variant, pso);
											});
										break;
									}

									// ★★★ GGMAX 3.34: SUPER QUICK OBJECTS - the opaque pipeline ladder.
									//
									// A clone of the pipeline just built for this permutation with ONLY the pixel
									// shader swapped. Everything else - vertex shader, blend, depth-stencil,
									// rasterizer, topology - is the stock desc, deliberately:
									//
									// ★ RENDERPASS_MAIN tests depth EQUAL against the Z-prepass. Reusing the stock VS
									// is therefore not tidiness, it is the correctness contract; a VS that computes
									// the same position by a different instruction schedule fails the equality test
									// and leaves an unwritten gbuffer that reads BLACK. Only the PS may change.
									//
									// Built for exactly the permutations RenderMeshes can ask for and no others -
									// MAIN, opaque blend, base PBR, stock depth mode, no tessellation, no mesh
									// shader. That gate has to mirror the selection site exactly, because
									// GetObjectPSO is find-only and an unbuilt variant means a silently dropped
									// draw (the 2.31 failure mode), while the selection site's fallback to
									// ggsuperquick = 0 is what keeps a not-yet-compiled rung from doing that.
									//
									// ⚠ Base PBR only. UNLIT is already cheaper than anything here; WATER and CARTOON
									// would stop reading as themselves; TERRAINBLENDED reads the terrain chunk
									// buffer and has no meaning without it. Those keep their stock shaders, so a
									// scene made of them will see less from this switch than an ordinary one.
									if (renderPass == RENDERPASS_MAIN
										&& blendMode == BLENDMODE_OPAQUE
										&& shaderType == (uint32_t)MaterialComponent::SHADERTYPE_PBR
										&& gg_depthmode == GGDEPTHMODE_STOCK
										&& tessellation == 0
										&& mesh_shader == 0)
									{
										PipelineStateDesc sqdesc = desc;
										// GGMAX 3.35: the reduced-layout VS goes with the reduced-layout PS. They are a
										// PAIR - a PS input signature must be a subset of the VS output signature, so
										// swapping only one of them is a pipeline validation failure, and swapping
										// neither leaves the vertex shader exporting attributes nothing reads.
										sqdesc.vs = &shaders[VSTYPE_OBJECT_GG_SUPERQUICK];
										sqdesc.hs = nullptr;
										sqdesc.ds = nullptr;
										RenderPassInfo renderpass_info;
										renderpass_info.rt_count = 1;
										renderpass_info.rt_formats[0] = format_rendertarget_main;
										renderpass_info.ds_format = format_depthbuffer_main;
										for (uint32_t gg_sq = 1; gg_sq <= 3; ++gg_sq)
										{
											sqdesc.ps = &shaders[PSTYPE_OBJECT_GG_SUPERQUICK_BEGIN + gg_sq - 1];
											const uint32_t msaa_support[] = { 1,2,4,8 };
											for (uint32_t msaa : msaa_support)
											{
												ObjectRenderingVariant sqvariant = variant;
												sqvariant.bits.ggsuperquick = gg_sq;
												sqvariant.bits.sample_count = msaa;
												renderpass_info.sample_count = msaa;
												PipelineState pso;
												device->CreatePipelineState(&sqdesc, &pso, gg_pso_lazy_object ? nullptr : &renderpass_info);
												wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
													SetObjectPSO(sqvariant, pso);
													});
											}
										}

										// ★★★ GGMAX 3.164: TERRAIN TRIPLANAR - the same gate, ONLY the pixel shader swapped. Unlike
										// the Super Quick clone above this keeps the STOCK vertex shader (desc.vs): the triplanar PS
										// reads the stock layout, and RENDERPASS_MAIN tests depth EQUAL against the prepass, which only a
										// bit-identical VS satisfies. Selected per draw for terrain chunk batches on the main camera
										// (RenderMeshes, gg_triplanar_enable), with a fall back to stock while it compiles.
										PipelineStateDesc tpdesc = desc;
										tpdesc.ps = &shaders[PSTYPE_OBJECT_GG_TERRAIN_TRIPLANAR];
										RenderPassInfo tp_rpi;
										tp_rpi.rt_count = 1;
										tp_rpi.rt_formats[0] = format_rendertarget_main;
										tp_rpi.ds_format = format_depthbuffer_main;
										const uint32_t tp_msaa_support[] = { 1,2,4,8 };
										for (uint32_t msaa : tp_msaa_support)
										{
											ObjectRenderingVariant tpvariant = variant;
											tpvariant.bits.ggterrain = 1;
											tpvariant.bits.sample_count = msaa;
											tp_rpi.sample_count = msaa;
											PipelineState pso;
											// review 3.164: register it only if it was created - an unregistered variant falls back to stock
											if (!device->CreatePipelineState(&tpdesc, &pso, gg_pso_lazy_object ? nullptr : &tp_rpi))
												continue;
											wi::eventhandler::Subscribe_Once(wi::eventhandler::EVENT_THREAD_SAFE_POINT, [=](uint64_t userdata) {
												SetObjectPSO(tpvariant, pso);
												});
										}
									}

									} // GGMAX 2.09: end gg_depthmode permutation loop
								}
							}
						}
					}
				});
			}
		}
	}

}
int IsPipelineCreationActive()
{
	int ret = 0;
	ret += raytracing_ctx.counter.load();
	ret += objectps_ctx.counter.load();
	ret += mesh_shader_ctx.counter.load();
	ret += object_pso_job_ctx.counter.load();
	return ret;
}
void LoadBuffers()
{
	GPUBufferDesc bd;
	bd.usage = Usage::DEFAULT;
	bd.size = sizeof(FrameCB);
	bd.bind_flags = BindFlag::CONSTANT_BUFFER;
	device->CreateBuffer(&bd, nullptr, &buffers[BUFFERTYPE_FRAMECB]);
	device->SetName(&buffers[BUFFERTYPE_FRAMECB], "buffers[BUFFERTYPE_FRAMECB]");

	bd.size = sizeof(IndirectDrawArgsInstanced) + (sizeof(XMFLOAT4) + sizeof(XMFLOAT4)) * 1000;
	bd.bind_flags = BindFlag::VERTEX_BUFFER | BindFlag::UNORDERED_ACCESS;
	bd.misc_flags = ResourceMiscFlag::BUFFER_RAW | ResourceMiscFlag::INDIRECT_ARGS;
	device->CreateBufferZeroed(&bd, &buffers[BUFFERTYPE_INDIRECT_DEBUG_0]);
	device->SetName(&buffers[BUFFERTYPE_INDIRECT_DEBUG_0], "buffers[BUFFERTYPE_INDIRECT_DEBUG_0]");
	device->CreateBufferZeroed(&bd, &buffers[BUFFERTYPE_INDIRECT_DEBUG_1]);
	device->SetName(&buffers[BUFFERTYPE_INDIRECT_DEBUG_1], "buffers[BUFFERTYPE_INDIRECT_DEBUG_1]");

	bd.size = sizeof(IndirectDrawArgsInstanced);
	bd.usage = Usage::READBACK;
	bd.bind_flags = {};
	bd.misc_flags = {};
	for (auto& buf : indirectDebugStatsReadback)
	{
		device->CreateBufferZeroed(&bd, &buf);
		device->SetName(&buf, "indirectDebugStatsReadback");
	}

	{
		// GGMAX BR-0034 part A: light-seen bits (one uint per tile bucket) + per-frame readbacks.
		GPUBufferDesc sd;
		sd.stride = sizeof(uint);
		sd.size = sizeof(uint) * GG_LIGHTSEEN_BUFFER_UINTS; // bits + the shader's "I ran" sentinel + the debug tile stats
		sd.usage = Usage::DEFAULT;
		sd.bind_flags = BindFlag::UNORDERED_ACCESS;
		sd.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
		device->CreateBufferZeroed(&sd, &ggLightSeenBuffer);
		device->SetName(&ggLightSeenBuffer, "ggLightSeenBuffer");
		device->CreateBufferZeroed(&sd, &ggLightSeenScratch);
		device->SetName(&ggLightSeenScratch, "ggLightSeenScratch");
		sd.usage = Usage::READBACK;
		sd.bind_flags = {};
		sd.misc_flags = {};
		sd.stride = 0;
		for (auto& buf : ggLightSeenReadback)
		{
			device->CreateBufferZeroed(&sd, &buf);
			device->SetName(&buf, "ggLightSeenReadback");
		}
	}

	{
		TextureDesc desc;
		desc.bind_flags = BindFlag::SHADER_RESOURCE;
		desc.format = Format::R8_UNORM;
		desc.height = 16;
		desc.width = 16;
		SubresourceData InitData;
		InitData.data_ptr = sheenLUTdata;
		InitData.row_pitch = desc.width;
		device->CreateTexture(&desc, &InitData, &textures[TEXTYPE_2D_SHEENLUT]);
		device->SetName(&textures[TEXTYPE_2D_SHEENLUT], "textures[TEXTYPE_2D_SHEENLUT]");
	}

	{
		TextureDesc desc;
		desc.type = TextureDesc::Type::TEXTURE_3D;
		desc.format = Format::R16_FLOAT;
		desc.width = 32;
		desc.height = 32;
		desc.depth = 32;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_3D_WIND]);
		device->SetName(&textures[TEXTYPE_3D_WIND], "textures[TEXTYPE_3D_WIND]");
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_3D_WIND_PREV]);
		device->SetName(&textures[TEXTYPE_3D_WIND_PREV], "textures[TEXTYPE_3D_WIND_PREV]");
	}
	{
		TextureDesc desc;
		desc.type = TextureDesc::Type::TEXTURE_2D;
		desc.format = Format::R8G8B8A8_UNORM;
		desc.width = 256;
		desc.height = 256;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_2D_CAUSTICS]);
		device->SetName(&textures[TEXTYPE_2D_CAUSTICS], "textures[TEXTYPE_2D_CAUSTICS]");
	}
}
void SetUpStates()
{
	RasterizerState rs;
	rs.fill_mode = FillMode::SOLID;
	rs.cull_mode = CullMode::BACK;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = true;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_FRONT] = rs;


	rs.fill_mode = FillMode::SOLID;
	rs.cull_mode = CullMode::BACK;
	rs.front_counter_clockwise = true;
	// Note: biases work slightly differently with unorm and float formats
	//	depth_bias				: needs to be tested when light is facing surface head-on (for example: directional light pointing down perpendicular to plane)
	//	slope_scaled_depth_bias	: needs to be tested when light gets more parallel to surface. This can cause holes in shadow maps at mismatching triangle orientations
	if (IsFormatUnorm(format_depthbuffer_shadowmap))
	{
		rs.depth_bias = -1;
		rs.slope_scaled_depth_bias = -4.0f;
		// GGMAX 1.57b: CLAMP the slope-scaled bias. With clamp 0 (= unbounded) the -4x slope
		// term explodes on grazing triangles: in D16 the bias unit is a full 1/65536 of the
		// cascade Z range (the DX11-era D32_FLOAT maps had a ~128x smaller unit for the same
		// numbers), so a grazing caster (shoulder/collar under a low sun) gets pushed tens of
		// world-inches away from the light and its cast shadow onto NEARBY receivers vanishes.
		// Animation wiggles triangles in/out of the explosion -> whole shadow blobs toggling
		// per frame on animated characters (user repro: back/neck flicker). Cap at 16 ULPs.
		rs.depth_bias_clamp = -16.0f / 65536.0f;
	}
	else
	{
		// GGMAX 1.58: DX11-era parity numbers for float shadow depth. The DX11 fork shipped
		// DepthBias=-1 / SlopeScaled=-4.0 / clamp 0 on its D32 maps for years without acne or
		// flicker (float bias units are exponent-scaled and tiny; the receiver-side feathered
		// compare in the sampler does the tolerance work). Upstream's untested -10/-3.4 kept
		// here for reference only.
		rs.depth_bias = -1;
		rs.slope_scaled_depth_bias = -4.0f;
		rs.depth_bias_clamp = 0;
	}
	rs.depth_clip_enable = false;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_SHADOW] = rs;
	rs.cull_mode = CullMode::NONE;
	rasterizers[RSTYPE_SHADOW_DOUBLESIDED] = rs;
	// GGMAX BR-0040: the slope-scaled bias is counted in SHADOW TEXELS (bias = scale x depth change per texel), so at a
	// low sun shadow resolution the same -4 pushes casters 8x further in world units at 128 than at 1024 (~25 units vs
	// ~3 on a 45-degree roof in cascade 0) - more than a station roof is thick, and sunlight reached the room below
	// (Lee, Riley's station level; DX11 does the same arithmetic). Below 1024 the slope bias is scaled by res/1024 so it
	// stays the 1024 size in world units; 1024/2048 keep the DX11 numbers exactly. Selected per draw for the SUN's
	// shadow pass only (ObjectRenderingVariant::ggshadowbias, gg_sun_shadow_bias_level). Constant bias and clamp kept.
	for (int gg_lvl = 1; gg_lvl <= 3; ++gg_lvl)
	{
		RasterizerState lowrs = rasterizers[RSTYPE_SHADOW];
		lowrs.slope_scaled_depth_bias = rasterizers[RSTYPE_SHADOW].slope_scaled_depth_bias / float(1 << gg_lvl);
		rasterizers[RSTYPE_SHADOW_GG_LOWRES_1 + gg_lvl - 1] = lowrs;
		lowrs.cull_mode = CullMode::NONE;
		rasterizers[RSTYPE_SHADOW_DOUBLESIDED_GG_LOWRES_1 + gg_lvl - 1] = lowrs;
	}
	// GGMAX BR-0063 round 5 (Lee: "more controls with wider setting margins ... over the level of ACNE ... for the various light
	// sources"): levels 4 and 5 push casters FURTHER than the stock -4 - slope -8 and -16. Only a user slider picks them (Sun
	// Shadow Bias 5/6, Spotlight Bias 5/6, Point Shadow Bias 5/6); every default stays where it was. They sit right after LOWRES_3
	// in each run so the code keeps indexing LOWRES_1 + level - 1.
	for (int gg_lvl = 4; gg_lvl <= 5; ++gg_lvl)
	{
		RasterizerState strongrs = rasterizers[RSTYPE_SHADOW];
		strongrs.slope_scaled_depth_bias = rasterizers[RSTYPE_SHADOW].slope_scaled_depth_bias * float(1 << (gg_lvl - 3));
		rasterizers[RSTYPE_SHADOW_GG_LOWRES_1 + gg_lvl - 1] = strongrs;
		strongrs.cull_mode = CullMode::NONE;
		rasterizers[RSTYPE_SHADOW_DOUBLESIDED_GG_LOWRES_1 + gg_lvl - 1] = strongrs;
	}
	static_assert(RSTYPE_SHADOW_GG_STRONG_5 == RSTYPE_SHADOW_GG_LOWRES_1 + 4 && RSTYPE_SHADOW_DOUBLESIDED_GG_STRONG_5 == RSTYPE_SHADOW_DOUBLESIDED_GG_LOWRES_1 + 4
		&& RSTYPE_SHADOW_GG_LOCALCLIP_STRONG_5 == RSTYPE_SHADOW_GG_LOCALCLIP + 5 && RSTYPE_SHADOW_DOUBLESIDED_GG_LOCALCLIP_STRONG_5 == RSTYPE_SHADOW_DOUBLESIDED_GG_LOCALCLIP + 5,
		"GGMAX BR-0063: the shadow bias rasterizer runs must stay contiguous");
	// GGMAX BR-0062: the LOCAL light (spot / point / rect) copies of the four shadow rasterizers above with DEPTH CLIP ON -
	// what the DX11 fork used for every shadow map (WickedRepo wiRenderer.cpp RSTYPE_SHADOW: DepthClipEnable = true). Upstream
	// turned depth clip off for all shadow passes so that sun casters outside a cascade's depth slab are clamped instead of
	// cut; that reason does not exist for a perspective local-light camera (near 0.1, far = the light's range: nothing behind
	// the light or past its range can shadow a lit receiver). Without the near plane a 170-degree spot's caster with a vertex just
	// in front of the light's plane keeps z/w far above 1, and the D32 bias (-1 x 2^(exp(max z)-23), slope -4, clamp 0 = none) can
	// then push the whole triangle to depth 0 = the clear value = lit; how big z gets after guard-band clipping is the GPU's own
	// business, so it differs by vendor. Depth clip ON caps z at 1 (DX11's numbers). Reported: on an NVIDIA GTX 1050
	// (Pascal) DX12 a spot one floor up lit the room below through its walls and door while DX11 on the same laptop and DX12
	// on an AMD RX 9060 XT blocked it (Lee, Naelurec "Galaxy Network"). The SUN keeps the states above unchanged.
	for (int gg_lvl = 0; gg_lvl <= 5; ++gg_lvl) // BR-0063 round 5: + 4..5 = STRONG
	{
		RasterizerState cliprs = gg_lvl == 0 ? rasterizers[RSTYPE_SHADOW] : rasterizers[RSTYPE_SHADOW_GG_LOWRES_1 + gg_lvl - 1];
		cliprs.depth_clip_enable = true;
		rasterizers[RSTYPE_SHADOW_GG_LOCALCLIP + gg_lvl] = cliprs;
		cliprs.cull_mode = CullMode::NONE;
		rasterizers[RSTYPE_SHADOW_DOUBLESIDED_GG_LOCALCLIP + gg_lvl] = cliprs;
	}

	rs.fill_mode = FillMode::WIREFRAME;
	rs.cull_mode = CullMode::BACK;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = true;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_WIRE] = rs;
	rs.antialiased_line_enable = true;
	rasterizers[RSTYPE_WIRE_SMOOTH] = rs;

	rs.fill_mode = FillMode::SOLID;
	rs.cull_mode = CullMode::NONE;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = true;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_DOUBLESIDED] = rs;

	rs.fill_mode = FillMode::WIREFRAME;
	rs.cull_mode = CullMode::NONE;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = true;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_WIRE_DOUBLESIDED] = rs;
	rs.antialiased_line_enable = true;
	rasterizers[RSTYPE_WIRE_DOUBLESIDED_SMOOTH] = rs;

	rs.fill_mode = FillMode::SOLID;
	rs.cull_mode = CullMode::FRONT;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = true;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_BACK] = rs;

	rs.fill_mode = FillMode::SOLID;
	rs.cull_mode = CullMode::NONE;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = false;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_OCCLUDEE] = rs;

	rs.fill_mode = FillMode::SOLID;
	rs.cull_mode = CullMode::FRONT;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = false;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
	rs.conservative_rasterization_enable = false;
	rasterizers[RSTYPE_SKY] = rs;

	rs.fill_mode = FillMode::SOLID;
	rs.cull_mode = CullMode::NONE;
	rs.front_counter_clockwise = true;
	rs.depth_bias = 0;
	rs.depth_bias_clamp = 0;
	rs.slope_scaled_depth_bias = 0;
	rs.depth_clip_enable = true;
	rs.multisample_enable = false;
	rs.antialiased_line_enable = false;
#ifdef VOXELIZATION_CONSERVATIVE_RASTERIZATION_ENABLED
	if (device->CheckCapability(GraphicsDeviceCapability::CONSERVATIVE_RASTERIZATION))
	{
		rs.conservative_rasterization_enable = true;
	}
	else
#endif // VOXELIZATION_CONSERVATIVE_RASTERIZATION_ENABLED
	{
		rs.forced_sample_count = 8;
	}
	rasterizers[RSTYPE_VOXELIZE] = rs;


	rs = rasterizers[RSTYPE_DOUBLESIDED];
	if (device->CheckCapability(GraphicsDeviceCapability::CONSERVATIVE_RASTERIZATION))
	{
		rs.conservative_rasterization_enable = true;
	}
	rasterizers[RSTYPE_LIGHTMAP] = rs;



	DepthStencilState dsd;
	dsd.depth_enable = true;
	dsd.depth_write_mask = DepthWriteMask::ALL;
	dsd.depth_func = ComparisonFunc::GREATER;

	dsd.stencil_enable = true;
	dsd.stencil_read_mask = 0;
	dsd.stencil_write_mask = 0xFF;
	dsd.front_face.stencil_func = ComparisonFunc::ALWAYS;
	dsd.front_face.stencil_pass_op = StencilOp::REPLACE;
	dsd.front_face.stencil_fail_op = StencilOp::KEEP;
	dsd.front_face.stencil_depth_fail_op = StencilOp::KEEP;
	dsd.back_face.stencil_func = ComparisonFunc::ALWAYS;
	dsd.back_face.stencil_pass_op = StencilOp::REPLACE;
	dsd.back_face.stencil_fail_op = StencilOp::KEEP;
	dsd.back_face.stencil_depth_fail_op = StencilOp::KEEP;
	depthStencils[DSSTYPE_DEFAULT] = dsd;

	dsd.depth_func = ComparisonFunc::GREATER_EQUAL;
	depthStencils[DSSTYPE_TRANSPARENT] = dsd;

	// GGMAX 2.08: same state with depth WRITE disabled — the DX11 fork's BLENDMODE_ALPHANOZ.
	// Depth test and stencil are deliberately left exactly as DSSTYPE_TRANSPARENT so the
	// selection-outline / SSS stencil bits and the sort order behave identically; the only
	// difference is that a half-transparent hair texel no longer occludes the strands behind it.
	dsd.depth_write_mask = DepthWriteMask::ZERO;
	depthStencils[DSSTYPE_TRANSPARENT_NODEPTHWRITE] = dsd;

	// GGMAX 2.09 note: the weapon carve's back-face colour fill needs depth READ, no write,
	// GREATER_EQUAL, stencil off — which is DSSTYPE_DEPTHREAD, already defined below. A dedicated
	// ALWAYS-compare state was tried and reverted: it painted the gun's back faces straight over the
	// glove, the same ordering fault as the earlier per-subset depth stamp.

	dsd.depth_write_mask = DepthWriteMask::ALL;
	dsd.depth_func = ComparisonFunc::GREATER;

	dsd.depth_write_mask = DepthWriteMask::ZERO;
	depthStencils[DSSTYPE_HOLOGRAM] = dsd;

	dsd.depth_enable = true;
	dsd.depth_write_mask = DepthWriteMask::ALL;
	dsd.depth_func = ComparisonFunc::GREATER;
	dsd.stencil_enable = false;
	depthStencils[DSSTYPE_SHADOW] = dsd;

	dsd.depth_enable = true;
	dsd.depth_write_mask = DepthWriteMask::ALL;
	dsd.depth_func = ComparisonFunc::GREATER;
	dsd.stencil_enable = false;
	depthStencils[DSSTYPE_CAPTUREIMPOSTOR] = dsd;


	dsd.depth_enable = true;
	dsd.stencil_enable = false;
	dsd.depth_write_mask = DepthWriteMask::ZERO;
	dsd.depth_func = ComparisonFunc::GREATER_EQUAL;
	depthStencils[DSSTYPE_DEPTHREAD] = dsd;

	dsd.depth_enable = false;
	dsd.stencil_enable = false;
	depthStencils[DSSTYPE_DEPTHDISABLED] = dsd;


	dsd.depth_enable = true;
	dsd.depth_write_mask = DepthWriteMask::ZERO;
	dsd.depth_func = ComparisonFunc::EQUAL;
	depthStencils[DSSTYPE_DEPTHREADEQUAL] = dsd;


	dsd.depth_enable = true;
	dsd.depth_write_mask = DepthWriteMask::ALL;
	dsd.depth_func = ComparisonFunc::GREATER;
	depthStencils[DSSTYPE_ENVMAP] = dsd;

	dsd.depth_enable = true;
	dsd.depth_write_mask = DepthWriteMask::ALL;
	dsd.depth_func = ComparisonFunc::ALWAYS;
	dsd.stencil_enable = false;
	depthStencils[DSSTYPE_WRITEONLY] = dsd;

	dsd.depth_enable = false;
	dsd.depth_write_mask = DepthWriteMask::ZERO;
	dsd.stencil_enable = true;
	dsd.stencil_read_mask = 0;
	dsd.front_face.stencil_func = ComparisonFunc::ALWAYS;
	dsd.front_face.stencil_pass_op = StencilOp::REPLACE;
	dsd.back_face = dsd.front_face;
	for (int i = 0; i < 8; ++i)
	{
		dsd.stencil_write_mask = uint8_t(1 << i);
		depthStencils[DSSTYPE_COPY_STENCIL_BIT_0 + i] = dsd;
	}

	dsd.stencil_write_mask = 0;
	dsd.front_face.stencil_func = ComparisonFunc::EQUAL;
	dsd.front_face.stencil_pass_op = StencilOp::KEEP;
	dsd.back_face = dsd.front_face;
	for (int i = 0; i < 8; ++i)
	{
		dsd.stencil_read_mask = uint8_t(1 << i);
		depthStencils[DSSTYPE_EXTRACT_STENCIL_BIT_0 + i] = dsd;
	}


	BlendState bd;
	bd.render_target[0].blend_enable = false;
	bd.render_target[0].render_target_write_mask = ColorWrite::ENABLE_ALL;
	bd.alpha_to_coverage_enable = false;
	bd.independent_blend_enable = false;
	blendStates[BSTYPE_OPAQUE] = bd;

	bd.render_target[0].src_blend = Blend::SRC_ALPHA;
	bd.render_target[0].dest_blend = Blend::INV_SRC_ALPHA;
	bd.render_target[0].blend_op = BlendOp::ADD;
	bd.render_target[0].src_blend_alpha = Blend::ONE;
	bd.render_target[0].dest_blend_alpha = Blend::INV_SRC_ALPHA;
	bd.render_target[0].blend_op_alpha = BlendOp::ADD;
	bd.render_target[0].blend_enable = true;
	bd.render_target[0].render_target_write_mask = ColorWrite::ENABLE_ALL;
	bd.alpha_to_coverage_enable = false;
	bd.independent_blend_enable = false;
	blendStates[BSTYPE_TRANSPARENT] = bd;

	bd.render_target[0].blend_enable = true;
	bd.render_target[0].src_blend = Blend::ONE;
	bd.render_target[0].dest_blend = Blend::INV_SRC_ALPHA;
	bd.render_target[0].blend_op = BlendOp::ADD;
	bd.render_target[0].src_blend_alpha = Blend::ONE;
	bd.render_target[0].dest_blend_alpha = Blend::INV_SRC_ALPHA;
	bd.render_target[0].blend_op_alpha = BlendOp::ADD;
	bd.render_target[0].render_target_write_mask = ColorWrite::ENABLE_ALL;
	bd.independent_blend_enable = false;
	bd.alpha_to_coverage_enable = false;
	blendStates[BSTYPE_PREMULTIPLIED] = bd;


	bd.render_target[0].blend_enable = true;
	bd.render_target[0].src_blend = Blend::SRC_ALPHA;
	bd.render_target[0].dest_blend = Blend::ONE;
	bd.render_target[0].blend_op = BlendOp::ADD;
	bd.render_target[0].src_blend_alpha = Blend::ZERO;
	bd.render_target[0].dest_blend_alpha = Blend::ONE;
	bd.render_target[0].blend_op_alpha = BlendOp::ADD;
	bd.render_target[0].render_target_write_mask = ColorWrite::ENABLE_ALL;
	bd.independent_blend_enable = false,
		bd.alpha_to_coverage_enable = false;
	blendStates[BSTYPE_ADDITIVE] = bd;


	bd.render_target[0].blend_enable = false;
	bd.render_target[0].render_target_write_mask = ColorWrite::DISABLE;
	bd.independent_blend_enable = false,
		bd.alpha_to_coverage_enable = false;
	blendStates[BSTYPE_COLORWRITEDISABLE] = bd;

	bd.render_target[0].src_blend = Blend::DEST_COLOR;
	bd.render_target[0].dest_blend = Blend::ZERO;
	bd.render_target[0].blend_op = BlendOp::ADD;
	bd.render_target[0].src_blend_alpha = Blend::DEST_ALPHA;
	bd.render_target[0].dest_blend_alpha = Blend::ZERO;
	bd.render_target[0].blend_op_alpha = BlendOp::ADD;
	bd.render_target[0].blend_enable = true;
	bd.render_target[0].render_target_write_mask = ColorWrite::ENABLE_ALL;
	bd.alpha_to_coverage_enable = false;
	bd.independent_blend_enable = false;
	blendStates[BSTYPE_MULTIPLY] = bd;

	bd.render_target[0].src_blend = Blend::INV_DEST_COLOR;
	bd.render_target[0].dest_blend = Blend::ZERO;
	bd.render_target[0].blend_op = BlendOp::ADD;
	bd.render_target[0].src_blend_alpha = Blend::DEST_ALPHA;
	bd.render_target[0].dest_blend_alpha = Blend::ZERO;
	bd.render_target[0].blend_op_alpha = BlendOp::ADD;
	bd.render_target[0].blend_enable = true;
	bd.render_target[0].render_target_write_mask = ColorWrite::ENABLE_ALL;
	bd.alpha_to_coverage_enable = false;
	bd.independent_blend_enable = false;
	blendStates[BSTYPE_INVERSE] = bd;

	bd.render_target[0].src_blend = Blend::ZERO;
	bd.render_target[0].dest_blend = Blend::SRC_COLOR;
	bd.render_target[0].blend_op = BlendOp::ADD;
	bd.render_target[0].src_blend_alpha = Blend::ONE;
	bd.render_target[0].dest_blend_alpha = Blend::ONE;
	bd.render_target[0].blend_op_alpha = BlendOp::MAX;
	bd.render_target[0].blend_enable = true;
	bd.render_target[0].render_target_write_mask = ColorWrite::ENABLE_ALL;
	bd.alpha_to_coverage_enable = false;
	bd.independent_blend_enable = false;
	blendStates[BSTYPE_TRANSPARENTSHADOW] = bd;





	SamplerDesc samplerDesc;
	samplerDesc.filter = Filter::MIN_MAG_MIP_LINEAR;
	samplerDesc.address_u = TextureAddressMode::MIRROR;
	samplerDesc.address_v = TextureAddressMode::MIRROR;
	samplerDesc.address_w = TextureAddressMode::MIRROR;
	samplerDesc.mip_lod_bias = 0.0f;
	samplerDesc.max_anisotropy = 0;
	samplerDesc.comparison_func = ComparisonFunc::NEVER;
	samplerDesc.border_color = SamplerBorderColor::TRANSPARENT_BLACK;
	samplerDesc.min_lod = 0;
	samplerDesc.max_lod = std::numeric_limits<float>::max();
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_LINEAR_MIRROR]);

	samplerDesc.filter = Filter::MIN_MAG_MIP_LINEAR;
	samplerDesc.address_u = TextureAddressMode::CLAMP;
	samplerDesc.address_v = TextureAddressMode::CLAMP;
	samplerDesc.address_w = TextureAddressMode::CLAMP;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_LINEAR_CLAMP]);

	samplerDesc.filter = Filter::MIN_MAG_MIP_LINEAR;
	samplerDesc.address_u = TextureAddressMode::WRAP;
	samplerDesc.address_v = TextureAddressMode::WRAP;
	samplerDesc.address_w = TextureAddressMode::WRAP;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_LINEAR_WRAP]);

	samplerDesc.filter = Filter::MIN_MAG_MIP_POINT;
	samplerDesc.address_u = TextureAddressMode::MIRROR;
	samplerDesc.address_v = TextureAddressMode::MIRROR;
	samplerDesc.address_w = TextureAddressMode::MIRROR;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_POINT_MIRROR]);

	samplerDesc.filter = Filter::MIN_MAG_MIP_POINT;
	samplerDesc.address_u = TextureAddressMode::WRAP;
	samplerDesc.address_v = TextureAddressMode::WRAP;
	samplerDesc.address_w = TextureAddressMode::WRAP;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_POINT_WRAP]);


	samplerDesc.filter = Filter::MIN_MAG_MIP_POINT;
	samplerDesc.address_u = TextureAddressMode::CLAMP;
	samplerDesc.address_v = TextureAddressMode::CLAMP;
	samplerDesc.address_w = TextureAddressMode::CLAMP;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_POINT_CLAMP]);

	samplerDesc.filter = Filter::ANISOTROPIC;
	samplerDesc.address_u = TextureAddressMode::CLAMP;
	samplerDesc.address_v = TextureAddressMode::CLAMP;
	samplerDesc.address_w = TextureAddressMode::CLAMP;
	samplerDesc.max_anisotropy = 16;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_ANISO_CLAMP]);

	samplerDesc.filter = Filter::ANISOTROPIC;
	samplerDesc.address_u = TextureAddressMode::WRAP;
	samplerDesc.address_v = TextureAddressMode::WRAP;
	samplerDesc.address_w = TextureAddressMode::WRAP;
	samplerDesc.max_anisotropy = 16;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_ANISO_WRAP]);

	samplerDesc.filter = Filter::ANISOTROPIC;
	samplerDesc.address_u = TextureAddressMode::MIRROR;
	samplerDesc.address_v = TextureAddressMode::MIRROR;
	samplerDesc.address_w = TextureAddressMode::MIRROR;
	samplerDesc.max_anisotropy = 16;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_ANISO_MIRROR]);

	samplerDesc.filter = Filter::ANISOTROPIC;
	samplerDesc.address_u = TextureAddressMode::WRAP;
	samplerDesc.address_v = TextureAddressMode::WRAP;
	samplerDesc.address_w = TextureAddressMode::WRAP;
	samplerDesc.max_anisotropy = 16;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_OBJECTSHADER]);

	samplerDesc.filter = Filter::ANISOTROPIC;
	samplerDesc.address_u = TextureAddressMode::CLAMP;
	samplerDesc.address_v = TextureAddressMode::CLAMP;
	samplerDesc.address_w = TextureAddressMode::CLAMP;
	samplerDesc.max_anisotropy = 16;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_OBJECTSHADER_CLAMP]);

	samplerDesc.filter = Filter::COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
	samplerDesc.address_u = TextureAddressMode::CLAMP;
	samplerDesc.address_v = TextureAddressMode::CLAMP;
	samplerDesc.address_w = TextureAddressMode::CLAMP;
	samplerDesc.mip_lod_bias = 0.0f;
	samplerDesc.max_anisotropy = 0;
	samplerDesc.comparison_func = ComparisonFunc::GREATER_EQUAL;
	device->CreateSampler(&samplerDesc, &samplers[SAMPLER_CMP_DEPTH]);
}

const GPUBuffer& GetIndexBufferForQuads(uint32_t max_quad_count)
{
	const size_t required_max_index = max_quad_count * 4u;

	static std::mutex locker;
	std::scoped_lock lock(locker);

	if (required_max_index < 65536u)
	{
		// 16-bit request:
		max_quad_count = std::max(65535u / 4u, max_quad_count); // minimum a full 16 bit index buffer request, avoid allocating multiple 16-bit small requests
		const size_t required_index_count = max_quad_count * 6u;

		static GPUBuffer indexBufferForQuads16;
		if (!indexBufferForQuads16.IsValid() || indexBufferForQuads16.desc.size / indexBufferForQuads16.desc.stride < required_index_count)
		{
			GPUBufferDesc bd;
			bd.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::INDEX_BUFFER;
			if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
			{
				bd.misc_flags |= ResourceMiscFlag::RAY_TRACING;
			}
			bd.format = Format::R16_UINT;
			bd.stride = GetFormatStride(bd.format);
			bd.size = bd.stride * required_index_count;
			auto fill_ib = [&](void* dst)
			{
				uint16_t* primitiveData = (uint16_t*)dst;
				for (uint16_t particleID = 0; particleID < uint16_t(max_quad_count); ++particleID)
				{
					uint16_t v0 = particleID * 4;
					uint32_t i0 = particleID * 6;
					primitiveData[i0 + 0] = v0 + 0;
					primitiveData[i0 + 1] = v0 + 1;
					primitiveData[i0 + 2] = v0 + 2;
					primitiveData[i0 + 3] = v0 + 2;
					primitiveData[i0 + 4] = v0 + 1;
					primitiveData[i0 + 5] = v0 + 3;
				}
			};
			device->CreateBuffer2(&bd, fill_ib, &indexBufferForQuads16);
			device->SetName(&indexBufferForQuads16, "wi::renderer::indexBufferForQuads16bit");
		}
		return indexBufferForQuads16;
	}

	// 32-bit request below:
	max_quad_count = wi::math::GetNextPowerOfTwo(max_quad_count); // reduce allocations by making larger fitting allocations
	const size_t required_index_count = max_quad_count * 6u;

	static GPUBuffer indexBufferForQuads32;
	if (!indexBufferForQuads32.IsValid() || indexBufferForQuads32.desc.size / indexBufferForQuads32.desc.stride < required_index_count)
	{
		GPUBufferDesc bd;
		bd.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::INDEX_BUFFER;
		if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
		{
			bd.misc_flags |= ResourceMiscFlag::RAY_TRACING;
		}
		bd.format = Format::R32_UINT;
		bd.stride = GetFormatStride(bd.format);
		bd.size = bd.stride * required_index_count;
		auto fill_ib = [&](void* dst)
		{
			uint32_t* primitiveData = (uint32_t*)dst;
			for (uint particleID = 0; particleID < max_quad_count; ++particleID)
			{
				uint32_t v0 = particleID * 4;
				uint32_t i0 = particleID * 6;
				primitiveData[i0 + 0] = v0 + 0;
				primitiveData[i0 + 1] = v0 + 1;
				primitiveData[i0 + 2] = v0 + 2;
				primitiveData[i0 + 3] = v0 + 2;
				primitiveData[i0 + 4] = v0 + 1;
				primitiveData[i0 + 5] = v0 + 3;
			}
		};
		device->CreateBuffer2(&bd, fill_ib, &indexBufferForQuads32);
		device->SetName(&indexBufferForQuads32, "wi::renderer::indexBufferForQuads32bit");
	}

	return indexBufferForQuads32;
}

// This is responsible to manage big chunks of GPUBuffer, each of which will be used for suballocations:
struct GPUSubAllocator
{
	// GGMAX Tier A3 (2026-08-02): 256 -> 128 MB. The pool only ever grows, in whole blocks, so
	// the granularity is pure rounding loss on the last block: the 19-demo audit found small
	// levels holding 512 MB with ~310 used. Halving the block halves that worst case (-128 MB on
	// a small level) and costs nothing on large ones, which simply take twice as many blocks.
	// NOTE the >blocksize/2 guard below: allocations over 64 MB now bypass suballocation and
	// become standalone buffers. That is the same total memory, just unpooled.
	static constexpr uint64_t blocksize = 128ull * 1024ull * 1024ull; // 128 MB
	struct Block
	{
		wi::allocator::PageAllocator allocator;
		GPUBuffer buffer;
	};
	wi::vector<Block> blocks;
	std::mutex locker;
} static suballocator;
BufferSuballocation SuballocateGPUBuffer(uint64_t size)
{
	if (size > GPUSubAllocator::blocksize / 2)
		return {}; // invalid, larger allocations than half block size will not be suballocated

	std::scoped_lock lock(suballocator.locker);

	// See if any of the large blocks can fulfill the allocation request:
	BufferSuballocation allocation;
	for (auto& block : suballocator.blocks)
	{
		allocation.allocation = block.allocator.allocate(size);
		if (allocation.allocation.IsValid())
		{
			allocation.alias = block.buffer;
			//wilog("SuballocateGPUBuffer allocated size: %s, pages: %d, free space remaining: %s", wi::helper::GetMemorySizeText(size).c_str(), block.allocator.page_count_from_bytes(size), wi::helper::GetMemorySizeText(allocation.allocation.allocator->allocator.storageReport().totalFreeSpace * block.allocator.page_size).c_str());
			return allocation;
		}
	}

	// Allocation couldn't be fulfilled, create new block:
	GPUBufferDesc desc;
	desc.size = GPUSubAllocator::blocksize;
	if (device->CheckCapability(GraphicsDeviceCapability::CACHE_COHERENT_UMA))
	{
		// In UMA mode, it is better to create UPLOAD buffer, this avoids one copy from UPLOAD to DEFAULT
		desc.usage = Usage::UPLOAD;
	}
	else
	{
		desc.usage = Usage::DEFAULT;
	}
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::VERTEX_BUFFER | BindFlag::INDEX_BUFFER | BindFlag::UNORDERED_ACCESS;
	desc.misc_flags = ResourceMiscFlag::ALIASING_BUFFER | ResourceMiscFlag::NO_DEFAULT_DESCRIPTORS;
	if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
	{
		desc.misc_flags |= ResourceMiscFlag::RAY_TRACING;
	}
	desc.alignment = device->GetMinOffsetAlignment(&desc);
	auto& block = suballocator.blocks.emplace_back();
	bool success = device->CreateBuffer(&desc, nullptr, &block.buffer);
	assert(success);
	device->SetName(&block.buffer, "GPUSubAllocator");
	block.allocator.init(desc.size, (uint32_t)desc.alignment, true);
	wilog("SuballocateGPUBuffer created buffer block with size: %s, with page size: %s, page count: %d", wi::helper::GetMemorySizeText(block.allocator.total_size_in_bytes()).c_str(), wi::helper::GetMemorySizeText(block.allocator.page_size).c_str(), (int)block.allocator.page_count);

	allocation.allocation = block.allocator.allocate(size);
	if (allocation.allocation.IsValid())
	{
		allocation.alias = block.buffer;
		//wilog("SuballocateGPUBuffer allocated size: %s, pages: %d, free space remaining: %s", wi::helper::GetMemorySizeText(size).c_str(), block.allocator.page_count_from_bytes(size), wi::helper::GetMemorySizeText(allocation.allocation.allocator->allocator.storageReport().totalFreeSpace * block.allocator.page_size).c_str());
	}
	return allocation;
}
// GGMAX 1.70 (VRAM census): report how much of the suballocator's 256MB blocks is actually
// in use. Blocks are only released when COMPLETELY empty, so a few pinned allocations can
// hold a whole block — this is the measurement that tells free-space from fragmentation.
void GG_GetSuballocatorStats(unsigned int* out_blocks, unsigned long long* out_total_bytes, unsigned long long* out_free_bytes)
{
	std::scoped_lock lock(suballocator.locker);
	unsigned long long total = 0, freebytes = 0;
	for (auto& block : suballocator.blocks)
	{
		total += block.allocator.total_size_in_bytes();
		if (block.allocator.allocator != nullptr)
		{
			freebytes += (unsigned long long)block.allocator.allocator->allocator.storageReport().totalFreeSpace * (unsigned long long)block.allocator.page_size;
		}
	}
	if (out_blocks) *out_blocks = (unsigned int)suballocator.blocks.size();
	if (out_total_bytes) *out_total_bytes = total;
	if (out_free_bytes) *out_free_bytes = freebytes;
}

void UpdateGPUSuballocator()
{
	std::scoped_lock lock(suballocator.locker);
	for (auto& block : suballocator.blocks)
	{
		block.allocator.update_deferred_release(device->GetFrameCount(), device->GetBufferCount());
	}
	for (size_t i = 0; i < suballocator.blocks.size(); ++i)
	{
		const auto& block = suballocator.blocks[i];
		if (block.allocator.is_empty())
		{
			wilog("deleted suballocation buffer block with size: %s, with page size: %s, page count: %d", wi::helper::GetMemorySizeText(block.allocator.total_size_in_bytes()).c_str(), wi::helper::GetMemorySizeText(block.allocator.page_size).c_str(), (int)block.allocator.page_count);
			suballocator.blocks.erase(suballocator.blocks.begin() + i);
			break;
		}
	}
}

void ModifyObjectSampler(const SamplerDesc& desc)
{
	if (initialized.load())
	{
		device->CreateSampler(&desc, &samplers[SAMPLER_OBJECTSHADER]);

		SamplerDesc desc2 = desc;
		desc2.address_u = TextureAddressMode::CLAMP;
		desc2.address_v = TextureAddressMode::CLAMP;
		desc2.address_w = TextureAddressMode::CLAMP;
		device->CreateSampler(&desc, &samplers[SAMPLER_OBJECTSHADER_CLAMP]);
	}
}

const std::string& GetShaderPath()
{
	return SHADERPATH;
}
void SetShaderPath(const std::string& path)
{
	SHADERPATH = path;
}
const std::string& GetShaderSourcePath()
{
	return SHADERSOURCEPATH;
}
void SetShaderSourcePath(const std::string& path)
{
	SHADERSOURCEPATH = path;
}
void ReloadShaders()
{
	wi::jobsystem::Wait(raytracing_ctx);
	wi::jobsystem::Wait(objectps_ctx);
	wi::jobsystem::Wait(mesh_shader_ctx);
	wi::jobsystem::Wait(object_pso_job_ctx);

	device->ClearPipelineStateCache();
	SHADER_ERRORS.store(0);
	SHADER_MISSING.store(0);

	wi::eventhandler::FireEvent(wi::eventhandler::EVENT_RELOAD_SHADERS, 0);
}

void Initialize()
{
	wi::Timer timer;

	SetUpStates();
	LoadBuffers();

	static wi::eventhandler::Handle handle2 = wi::eventhandler::Subscribe(wi::eventhandler::EVENT_RELOAD_SHADERS, [](uint64_t userdata) { LoadShaders(); });
	LoadShaders();

	wilog("wi::renderer Initialized (%d ms)", (int)std::round(timer.elapsed()));
	initialized.store(true);
}
void ClearWorld(Scene& scene)
{
	scene.Clear();
}

// Don't store this structure on heap!
struct SHCAM
{
	XMMATRIX view_projection;
	Frustum frustum;					// This frustum can be used for intersection test with wiPrimitive primitives
	BoundingFrustum boundingfrustum;	// This boundingfrustum can be used for frustum vs frustum intersection test

	inline void init(const XMFLOAT3& eyePos, const XMFLOAT4& rotation, float nearPlane, float farPlane, float fov, XMVECTOR default_forward = XMVectorSet(0.0f, -1.0f, 0.0f, 0.0f), XMVECTOR default_up = XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f), float aspect = 1)
	{
		const XMVECTOR E = XMLoadFloat3(&eyePos);
		const XMVECTOR Q = XMQuaternionNormalize(XMLoadFloat4(&rotation));
		const XMMATRIX rot = XMMatrixRotationQuaternion(Q);
		const XMVECTOR to = XMVector3TransformNormal(default_forward, rot);
		const XMVECTOR up = XMVector3TransformNormal(default_up, rot);
		const XMMATRIX V = XMMatrixLookToLH(E, to, up);
		const XMMATRIX P = XMMatrixPerspectiveFovLH(fov, aspect, farPlane, nearPlane);
		view_projection = XMMatrixMultiply(V, P);
		frustum.Create(view_projection);

		BoundingFrustum::CreateFromMatrix(boundingfrustum, P);
		std::swap(boundingfrustum.Near, boundingfrustum.Far);
		boundingfrustum.Transform(boundingfrustum, XMMatrixInverse(nullptr, V));
		XMStoreFloat4(&boundingfrustum.Orientation, XMQuaternionNormalize(XMLoadFloat4(&boundingfrustum.Orientation)));
	};
	// GGMAX 2026-12-09 (wide-spot RIM shadows): an OFF-CENTRE reversed-Z perspective camera looking along 'to' with 'up',
	// covering view.x/view.z in [tl, tr] and view.y/view.z in [tb, tt] (tan space). Same depth mapping as init()
	// (XMMatrixPerspectiveFovLH(fov, aspect, far, near) == OffCenterLH(tan*far bounds, far, near)), so a map built here
	// stores exactly the depths init() would for the same axis, near and far.
	inline void init_offcenter(const XMFLOAT3& eyePos, XMVECTOR to, XMVECTOR up, float nearPlane, float farPlane, float tl, float tr, float tb, float tt)
	{
		const XMVECTOR E = XMLoadFloat3(&eyePos);
		const XMMATRIX V = XMMatrixLookToLH(E, to, up);
		const XMMATRIX P = XMMatrixPerspectiveOffCenterLH(tl * farPlane, tr * farPlane, tb * farPlane, tt * farPlane, farPlane, nearPlane);
		view_projection = XMMatrixMultiply(V, P);
		frustum.Create(view_projection);

		BoundingFrustum::CreateFromMatrix(boundingfrustum, P);
		std::swap(boundingfrustum.Near, boundingfrustum.Far);
		boundingfrustum.Transform(boundingfrustum, XMMatrixInverse(nullptr, V));
		XMStoreFloat4(&boundingfrustum.Orientation, XMQuaternionNormalize(XMLoadFloat4(&boundingfrustum.Orientation)));
	};
};
// GGMAX 2026-12-09 (Lee: "I love the RIM idea" - for spots wider than ~140 deg): a SPOT whose FULL cone is wider than
// gg_spot_rim_shadow_deg draws its shadow into FIVE perspective maps aligned to the light instead of ONE map whose FOV = the
// cone (a 170-deg map's texel at the axis is 4.2x coarser per axis than a 140-deg map's - measured: the floor leak at the slab
// base in Galaxy Network SPOT2 tracks that texel size exactly). The five maps are the light-space cube minus its back face:
//   tile 0 = CENTRE: on the light's own axis, 90 deg (x GG_SPOT_RIM_EXPAND) - the same axis, near, far and depths as today's
//            map, only its FOV is narrower, so everything within 45 deg of the axis is drawn exactly as now, just finer;
//   tiles 1-4 = RIM: the +X / -X / +U / -U side faces, each cropped to its forward half (a cone of at most 170 deg never reaches
//            the backward half), N/2 x N.
// Packed as one 3N x N strip [centre N][+X N/2][-X N/2][+U N/2][-U N/2]; N = spot setting x gg_spot_rim_face_scale (0.577 =
// the same atlas area as the square map) -> a flat ~1.7 mrad texel at any cone up to 170 vs 2.68 for today's map at 140 (the
// last clean cone in SPOT2) and 11.2 at 170. Every seam sits 45 deg off the axis, never under the light. The strip SHAPE
// (w == 3h) is the per-frame latch: only UpdateVisibility asks gg_SpotUsesRimShadow; the entity fill and the draw read the
// shape of the rect it produced, so a cone or knob change can never leave the strip and its receiver disagreeing for a frame.
// Kept from the spot path: near plane, slope bias (spot / Double-Sided levels), the 1.5x range caster sphere, and each
// receiver's own compare (engine: feathered gather; GG terrain/trees/grass: its stock sample_shadow). 0 = off = stock.
// The cube-face experiment before this (17c05d6f, reverted 00e11a42) used WORLD-aligned 839-px faces switched on at 120 deg,
// which were coarser than the single map below ~135 deg and moved acne onto a box: hence light-aligned, finer, and >= 140.
// TEST DEFAULT 2026-12-09 (Lee's manual check; keep or revert = set back to 0.0f): spots WIDER than 130 deg use the rim maps,
// so Lee's 140 "sweet spot" lights get them too (SPOT2: rim == stock at 100-130 within noise, cleaner from 140: 1,358 -> 318).
float gg_spot_rim_shadow_deg = 130.0f;
float gg_spot_rim_face_scale = 0.577f;
// The spot shadow near plane (gg_spot_shadow_near: > 0 absolute, < 0 fraction of the range), shared by the single map and the
// rim maps so they store the same depths and the same feather.
// 2026-12-09 pre-cut review of 091226: the FRACTION mode is capped at this many GG units. Depth clip ON (BR-0062) drops every
// caster nearer the light than the near plane, so range / 100 alone (10 units at range 1000, 50 at 5000) let a spot placed
// that close to a wall, floor or door shine straight through it - BR-0062's own symptom. SPOT2 light 538 (range 1000) A/B,
// light-only at Lee's view: near 10 floor 0 / blue wall 45; near 4 = 359 / 471 (14 px brighter in the whole frame); near 2
// = 1,939 / 1,640; near 0.1 (stock) = 1,102,389 / 259,388. Absolute mode (spotnear > 0) is not capped (A/B).
float gg_spot_shadow_near_cap = 4.0f;
// GGMAX BR-0063 round 5: GG's per-level "Spot Shadow Softness" - 0 = Default (the cap above), > 0 = this cap instead (GG
// units; 0.1 = DX11's near plane, the widest feather: hides acne on grazing-lit surfaces, lets light creep past thin walls).
// Written every frame by GG; GG calls InvalidateLocalShadows when it changes (the near plane is not in the cache key).
float gg_spot_shadow_near_cap_user = 0.0f;
static float gg_SpotShadowNear(const LightComponent& light)
{
	const float gg_range = light.GetRange();
	const float gg_cap = gg_spot_shadow_near_cap_user > 0.0f ? gg_spot_shadow_near_cap_user : gg_spot_shadow_near_cap;
	const float gg_near = gg_spot_shadow_near < 0 ? std::min(-gg_spot_shadow_near * gg_range, gg_cap) : gg_spot_shadow_near;
	return clamp(gg_near, 0.01f, gg_range * 0.5f);
}
// The ONLY place that decides rim vs single map (UpdateVisibility's rect sizing). Everything after reads the rect shape.
static bool gg_SpotUsesRimShadow(const LightComponent& light)
{
	return gg_spot_rim_shadow_deg > 0.0f && light.type == LightComponent::SPOT && light.forced_shadow_resolution < 0
		&& light.outerConeAngle * 2.0f > XMConvertToRadians(gg_spot_rim_shadow_deg);
}
// The latch: a SPOT's shadow rect is square unless UpdateVisibility made it a rim strip (3N x N).
static inline bool gg_SpotRimRect(const LightComponent& light, const wi::rectpacker::Rect& r)
{
	return light.type == LightComponent::SPOT && r.h > 0 && r.w == r.h * 3;
}
// The five rim cameras, in tile order (see above). The light's frame is SHCAM::init's: forward F = rot(0,-1,0), U = rot(0,0,1),
// X = U x F (XMMatrixLookToLH's x axis), so tile 0's view x/y are exactly today's spot map's. For the side faces LookToLH(to, up)
// gives view.x = up x to: +X with up U -> -F, -X with up U -> +F, +U with up X -> +F, -U with up X -> -F; so the forward half
// of every side face is a view.x half-range and its view.y spans [-t, t]. The shader's tile pick (shadowHF.hlsli
// gg_spot_rim_shadow_coords) relies on this exact order and orientation.
static void CreateSpotRimShadowCams(const LightComponent& light, SHCAM cams[5])
{
	const float t = GG_SPOT_RIM_EXPAND;
	const float zn = gg_SpotShadowNear(light);
	const float zf = std::max(1.0f, light.GetRange());
	const XMMATRIX rot = XMMatrixRotationQuaternion(XMQuaternionNormalize(XMLoadFloat4(&light.rotation)));
	const XMVECTOR F = XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(0, -1, 0, 0), rot));
	const XMVECTOR U0 = XMVector3TransformNormal(XMVectorSet(0, 0, 1, 0), rot);
	const XMVECTOR X = XMVector3Normalize(XMVector3Cross(U0, F));
	const XMVECTOR U = XMVector3Cross(F, X);
	cams[0].init_offcenter(light.position, F, U, zn, zf, -t, t, -t, t);
	cams[1].init_offcenter(light.position, X, U, zn, zf, -t, 0, -t, t);
	cams[2].init_offcenter(light.position, -X, U, zn, zf, 0, t, -t, t);
	cams[3].init_offcenter(light.position, U, X, zn, zf, 0, t, -t, t);
	cams[4].init_offcenter(light.position, -U, X, zn, zf, -t, 0, -t, t);
}
inline void CreateSpotLightShadowCam(const LightComponent& light, SHCAM& shcam)
{
	if (light.type == LightComponent::RECTANGLE)
	{
		XMVECTOR P = XMLoadFloat3(&light.position);
		static float backoffset = 1.0f;
		XMVECTOR P2 = P - XMLoadFloat3(&light.direction) * backoffset; // back offset hack to fixup the shadow projection limits
		float fov = XMVectorGetX(XMVector3AngleBetweenNormals(XMVector3Normalize(XMVectorSet(0, -light.height, backoffset, 0)), XMVector3Normalize(XMVectorSet(0, light.height, backoffset, 0))));
		fov = clamp(fov, XM_PIDIV4, XM_PI * 0.9f);
		float aspect = light.length / std::max(0.01f, light.height);
		XMFLOAT3 pos;
		XMStoreFloat3(&pos, P2);
		shcam.init(pos, light.rotation, backoffset, light.GetRange(), fov, XMVectorSet(0.0f, 0.0f, -1.0f, 0.0f), XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f), aspect); // rect light is pointing to -Z by default
	}
	else
	{
		// GGMAX 2026-12-09: near plane from gg_spot_shadow_near (stock 0.1; see its definition). Every spot shadow matrix -
		// the render pass AND the receivers' - comes from this function, so they always agree.
		shcam.init(light.position, light.rotation, gg_SpotShadowNear(light), light.GetRange(), light.outerConeAngle * 2);
	}
}
inline void CreateDirLightShadowCams(const LightComponent& light, CameraComponent camera, SHCAM* shcams, size_t shcam_count, const wi::rectpacker::Rect& shadow_rect, const Sphere* dedicated_shadows = nullptr, size_t dedicated_shadow_count = 0)
{
	// remove camera jittering
	camera.jitter = XMFLOAT2(0, 0);
	camera.UpdateCamera();

	const XMMATRIX lightRotation = XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation));
	const XMVECTOR to = XMVector3TransformNormal(XMVectorSet(0.0f, -1.0f, 0.0f, 0.0f), lightRotation);
	const XMVECTOR up = XMVector3TransformNormal(XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f), lightRotation);
	const XMMATRIX lightView = XMMatrixLookToLH(XMVectorZero(), to, up); // important to not move (zero out eye vector) the light view matrix itself because texel snapping must be done on projection matrix!
	const float farPlane = camera.zFarP;

	// Unproject main frustum corners into world space (notice the reversed Z projection!):
	const XMMATRIX unproj = camera.GetInvViewProjection();
	const XMVECTOR frustum_corners[] =
	{
		XMVector3TransformCoord(XMVectorSet(-1, -1, 1, 1), unproj),	// near
		XMVector3TransformCoord(XMVectorSet(-1, -1, 0, 1), unproj),	// far
		XMVector3TransformCoord(XMVectorSet(-1, 1, 1, 1), unproj),	// near
		XMVector3TransformCoord(XMVectorSet(-1, 1, 0, 1), unproj),	// far
		XMVector3TransformCoord(XMVectorSet(1, -1, 1, 1), unproj),	// near
		XMVector3TransformCoord(XMVectorSet(1, -1, 0, 1), unproj),	// far
		XMVector3TransformCoord(XMVectorSet(1, 1, 1, 1), unproj),	// near
		XMVector3TransformCoord(XMVectorSet(1, 1, 0, 1), unproj),	// far
	};

	// Compute shadow cameras:
	for (int cascade = 0; cascade < shcam_count; ++cascade)
	{
		const bool dedicated_cascade = cascade < dedicated_shadow_count;

		XMVECTOR center = XMVectorZero();
		float radius = 0;

		if (dedicated_cascade)
		{
			// Dedicated shadow sphere is used as-is:
			const Sphere& sphere = dedicated_shadows[cascade];
			center = XMVector3Transform(XMLoadFloat3(&sphere.center), lightView);
			radius = sphere.radius;
		}
		else
		{
			// Compute cascade bounds in light-view-space from the main frustum corners:
			const int near_index = cascade - 1 - (int)dedicated_shadow_count;
			const int far_index = cascade - (int)dedicated_shadow_count;
			const float split_near = cascade == dedicated_shadow_count ? 0 : light.cascade_distances[near_index] / farPlane;
			const float split_far = light.cascade_distances[far_index] / farPlane;
			const XMVECTOR corners[] =
			{
				XMVector3Transform(XMVectorLerp(frustum_corners[0], frustum_corners[1], split_near), lightView),
				XMVector3Transform(XMVectorLerp(frustum_corners[0], frustum_corners[1], split_far), lightView),
				XMVector3Transform(XMVectorLerp(frustum_corners[2], frustum_corners[3], split_near), lightView),
				XMVector3Transform(XMVectorLerp(frustum_corners[2], frustum_corners[3], split_far), lightView),
				XMVector3Transform(XMVectorLerp(frustum_corners[4], frustum_corners[5], split_near), lightView),
				XMVector3Transform(XMVectorLerp(frustum_corners[4], frustum_corners[5], split_far), lightView),
				XMVector3Transform(XMVectorLerp(frustum_corners[6], frustum_corners[7], split_near), lightView),
				XMVector3Transform(XMVectorLerp(frustum_corners[6], frustum_corners[7], split_far), lightView),
			};

			// Compute cascade bounding sphere center:
			for (int j = 0; j < arraysize(corners); ++j)
			{
				center = XMVectorAdd(center, corners[j]);
			}
			center = center / float(arraysize(corners));

			// Compute cascade bounding sphere radius:
			for (int j = 0; j < arraysize(corners); ++j)
			{
				radius = std::max(radius, XMVectorGetX(XMVector3Length(XMVectorSubtract(corners[j], center))));
			}
		}

		// Fit AABB onto bounding sphere:
		XMVECTOR vRadius = XMVectorReplicate(radius);
		XMVECTOR vMin = XMVectorSubtract(center, vRadius);
		XMVECTOR vMax = XMVectorAdd(center, vRadius);

		// Snap cascade to texel grid:
		const XMVECTOR extent = XMVectorSubtract(vMax, vMin);
		const XMVECTOR texelSize = extent / float(shadow_rect.w);
		vMin = XMVectorFloor(vMin / texelSize) * texelSize;
		vMax = XMVectorFloor(vMax / texelSize) * texelSize;
		center = (vMin + vMax) * 0.5f;

		XMFLOAT3 _center;
		XMStoreFloat3(&_center, center);

		// clipping extrusion for projection:
		//	Tight Z distribution for precision (16-bit unorm especially) but allowing some extra room for cascade blending in Z
		{
			XMFLOAT3 _min;
			XMFLOAT3 _max;
			XMStoreFloat3(&_min, vMin);
			XMStoreFloat3(&_max, vMax);
			float ext = abs(_center.z - _min.z);
			ext *= 4;
			// GGMAX 1.59c note: stock Z range restored for dedicated slots (1.59b's extensions
			// REVERTED). The rectangular ground artifacts near characters were never caused by
			// near-plane depth clamping (clamped casters are geometrically correct blockers in
			// ortho) — they were the cascade Z-EDGE BLEND BAND sampling the NEXT matrix slot,
			// which for dedicated slot i is ANOTHER character's slot with unrelated content
			// (border-clamped edge texels smeared across the band). Fixed at the true root in
			// lightingHF.hlsli: the blend fallback now requires the pixel to actually be inside
			// the next cascade (is_saturated), which concentric sun cascades always satisfy.
			_min.z = _center.z - ext;
			_max.z = _center.z + ext;

			const XMMATRIX lightProjection = XMMatrixOrthographicOffCenterLH(_min.x, _max.x, _min.y, _max.y, _max.z, _min.z); // notice reversed Z!
			shcams[cascade].view_projection = XMMatrixMultiply(lightView, lightProjection);
		}

		// culling extrusion for frustum:
		//	This only affects the frustum, which is for frustum culling draw call selection
		//	It is coarser to allow far away casters to be drawn. Far away casters can be outside real projection, and their depth will be clamped (depth clip is off)
		{
			XMFLOAT3 _min;
			XMFLOAT3 _max;
			XMStoreFloat3(&_min, vMin);
			XMStoreFloat3(&_max, vMax);
			float ext = abs(_center.z - _min.z);
			// GGMAX 2.28: the stock floor here was `min(2000, farPlane) * 0.5` = 1000 units, a
			// metres-scale constant in an inch-scale world (25 m of caster allowance), which made
			// shadows pop as their casters left view. gg_shadow_caster_extrude replaces it; 0
			// restores stock exactly. Note `ext` still wins when the cascade is naturally larger,
			// so this only lifts the NEAR cascades where the floor governs.
			const float ggExtrudeFloor = (gg_shadow_caster_extrude > 0.0f)
				? std::min(gg_shadow_caster_extrude, farPlane)
				: std::min(2000.0f, farPlane) * 0.5f;
			ext = std::max(ext, ggExtrudeFloor);
			_min.z = _center.z - ext;
			_max.z = _center.z + ext;

			// For the frustum, it is extended in Z for culling
			const XMMATRIX lightProjection = XMMatrixOrthographicOffCenterLH(_min.x, _max.x, _min.y, _max.y, _max.z, _min.z); // notice reversed Z!
			shcams[cascade].frustum.Create(XMMatrixMultiply(lightView, lightProjection));
		}
	}

}
inline void CreateCubemapCameras(const XMFLOAT3& position, float zNearP, float zFarP, SHCAM* shcams, size_t shcam_count)
{
	assert(shcam_count == 6);
	shcams[0].init(position, XMFLOAT4(0.5f, -0.5f, -0.5f, -0.5f), zNearP, zFarP, XM_PIDIV2); //+x
	shcams[1].init(position, XMFLOAT4(0.5f, 0.5f, 0.5f, -0.5f), zNearP, zFarP, XM_PIDIV2); //-x
	shcams[2].init(position, XMFLOAT4(1, 0, 0, -0), zNearP, zFarP, XM_PIDIV2); //+y
	shcams[3].init(position, XMFLOAT4(0, 0, 0, -1), zNearP, zFarP, XM_PIDIV2); //-y
	shcams[4].init(position, XMFLOAT4(0.707f, 0, 0, -0.707f), zNearP, zFarP, XM_PIDIV2); //+z
	shcams[5].init(position, XMFLOAT4(0, 0.707f, 0.707f, 0), zNearP, zFarP, XM_PIDIV2); //-z
}

ForwardEntityMaskCB ForwardEntityCullingCPU(const Visibility& vis, const AABB& batch_aabb, RENDERPASS renderPass)
{
	// Performs CPU light culling for a renderable batch:
	//	Similar to GPU-based tiled light culling, but this is only for simple forward passes (drawcall-granularity)

	ForwardEntityMaskCB cb;
	cb.xForwardLightMask.x = 0;
	cb.xForwardLightMask.y = 0;
	cb.xForwardDecalMask = 0;
	cb.xForwardEnvProbeMask = 0;

	uint32_t buckets[2] = { 0,0 };
	// GGMAX 3.129: the shader (shadingHF ForwardLighting) loads lights().first_item() + bit, a slot of the type-sorted
	// frameCB.lights - so walk those slots (UpdatePerFrameData recorded which scene light each holds), not
	// visibleLights. Directional lights come first, so the 64-light cap now drops the farthest-down point/rect lights
	// of the frame, never the sun. The table describes the frame CB every capture binds, whichever vis is passed;
	// its light indices are only meaningful in the scene they were recorded from (otherwise no lights).
	const uint32_t gg_slot_n = vis.scene == gg_fwd_slot_scene ? std::min(gg_fwd_slot_count, GG_FWD_LIGHT_SLOTS) : 0u;
	const uint32_t gg_light_n = (uint32_t)std::min(vis.scene->aabb_lights.size(), vis.scene->lights.GetCount());
	if (gg_forward_lightmask_slots)
	{
		for (uint32_t slot = 0; slot < gg_slot_n; ++slot)
		{
			const uint32_t lightIndex = gg_fwd_slot_light[slot];
			if (lightIndex < gg_light_n && vis.scene->aabb_lights[lightIndex].intersects(batch_aabb))
			{
				buckets[slot / 32] |= 1u << (slot % 32);
			}
		}
	}
	else
	{
	for (size_t i = 0; i < std::min(size_t(64), vis.visibleLights.size()); ++i) // only support indexing 64 lights at max for now
	{
		const uint32_t lightIndex = vis.visibleLights[i];
		const AABB& light_aabb = vis.scene->aabb_lights[lightIndex];
		if (light_aabb.intersects(batch_aabb))
		{
			const uint8_t bucket_index = uint8_t(i / 32);
			const uint8_t bucket_place = uint8_t(i % 32);
			buckets[bucket_index] |= 1 << bucket_place;
		}
	}
	}
	cb.xForwardLightMask.x = buckets[0];
	cb.xForwardLightMask.y = buckets[1];

	// GGMAX 3.129: audit of the mask against the slot table, whichever path built it: a set bit is right only if its
	// slot holds a light that touches the batch. For the slots path this is 0 by construction - it measures how far
	// the STOCK mask is off. Whether the table matches the uploaded entity array is a separate check
	// (harness DUMP_FWDLIGHTMASK TABLECHECK reads RenderPath3D::frameCB.entityArray).
	const int gg_audit_pass = renderPass == RENDERPASS_ENVMAPCAPTURE ? 0 : (renderPass == RENDERPASS_VOXELIZE ? 1 : -1);
	if (gg_forward_lightmask_audit && gg_audit_pass >= 0)
	{
		uint64_t bits = 0, wrong = 0, missed = 0, overcap = 0;
		for (uint32_t slot = 0; slot < GG_FWD_LIGHT_SLOTS; ++slot)
		{
			const bool set = (buckets[slot / 32] >> (slot % 32)) & 1u;
			const uint32_t lightIndex = slot < gg_slot_n ? gg_fwd_slot_light[slot] : ~0u;
			const bool touches = lightIndex < gg_light_n && vis.scene->aabb_lights[lightIndex].intersects(batch_aabb);
			bits += set ? 1 : 0;
			wrong += (set && !touches) ? 1 : 0;
			missed += (!set && touches) ? 1 : 0;
		}
		// slots 64+ are not in the table: count visible lights that touch the batch beyond the first 64 slots
		// (also counts lights dropped at SHADER_ENTITY_COUNT, which never reach the GPU either)
		if (gg_fwd_slot_count > GG_FWD_LIGHT_SLOTS)
		{
			uint32_t touching_all = 0, touching_table = 0;
			for (uint32_t lightIndex : vis.visibleLights)
			{
				if (lightIndex < gg_light_n && vis.scene->aabb_lights[lightIndex].intersects(batch_aabb))
					touching_all++;
			}
			for (uint32_t slot = 0; slot < gg_slot_n; ++slot)
			{
				const uint32_t lightIndex = gg_fwd_slot_light[slot];
				if (lightIndex < gg_light_n && vis.scene->aabb_lights[lightIndex].intersects(batch_aabb))
					touching_table++;
			}
			overcap = touching_all > touching_table ? touching_all - touching_table : 0;
		}
		gg_fwd_audit[gg_audit_pass][0].fetch_add(1);
		gg_fwd_audit[gg_audit_pass][1].fetch_add(bits);
		gg_fwd_audit[gg_audit_pass][2].fetch_add(wrong);
		gg_fwd_audit[gg_audit_pass][3].fetch_add(missed);
		gg_fwd_audit[gg_audit_pass][4].fetch_add(overcap);
	}

	for (size_t i = 0; i < std::min(size_t(32), vis.visibleDecals.size()); ++i)
	{
		const uint32_t decalIndex = vis.visibleDecals[vis.visibleDecals.size() - 1 - i]; // note: reverse order, for correct blending!
		const AABB& decal_aabb = vis.scene->aabb_decals[decalIndex];
		if (decal_aabb.intersects(batch_aabb))
		{
			const uint8_t bucket_place = uint8_t(i % 32);
			cb.xForwardDecalMask |= 1 << bucket_place;
		}
	}

	if (renderPass != RENDERPASS_ENVMAPCAPTURE)
	{
		for (size_t i = 0; i < std::min(size_t(32), vis.visibleEnvProbes.size()); ++i)
		{
			const uint32_t probeIndex = vis.visibleEnvProbes[vis.visibleEnvProbes.size() - 1 - i]; // note: reverse order, for correct blending!
			const AABB& probe_aabb = vis.scene->aabb_probes[probeIndex];
			if (probe_aabb.intersects(batch_aabb))
			{
				const uint8_t bucket_place = uint8_t(i % 32);
				cb.xForwardEnvProbeMask |= 1 << bucket_place;
			}
		}
	}

	return cb;
}

void Workaround(const int bug , CommandList cmd)
{
	if (bug == 1)
	{
		//PE: Strange DX12 bug, we must change the pso/pipeline state, just one time.
		//PE: After this there will be no "black dots" or culling/depth errors.
		//PE: This bug only happen on some nvidia cards ?
		//PE: https://github.com/turanszkij/WickedEngine/issues/450#issuecomment-1143647323

		//PE: We MUST use RENDERPASS_VOXELIZE (DSSTYPE_DEPTHDISABLED) or it will not work ?
		wi::jobsystem::Wait(object_pso_job_ctx);
		ObjectRenderingVariant variant = {};
		variant.bits.renderpass = RENDERPASS_VOXELIZE;
		variant.bits.blendmode = BLENDMODE_OPAQUE;
		variant.bits.sample_count = 1;
		const PipelineState* pso = GetObjectPSO(variant);
		// GGMAX 2.09: GetObjectPSO is find-only now and returns nullptr for a variant LoadShaders did
		// not build — this was the one read site with no null check, and it fed BindPipelineState
		// directly. (RENDERPASS_VOXELIZE object pipelines are skipped entirely when VXGI is off, which
		// gg_pso_trim does by default, so nullptr here is reachable rather than theoretical.)
		if (pso == nullptr || !pso->IsValid())
			return;

		device->EventBegin("Workaround 1", cmd);
		device->RenderPassBegin(nullptr, 0, cmd);
		device->BindPipelineState(pso, cmd);
		device->DrawIndexedInstanced(0, 0, 0, 0, 0, cmd); //PE: Just need predraw(cmd);
		device->RenderPassEnd(cmd);
		device->EventEnd(cmd);
	}
	return;
}

// GGMAX 2026-08-05 (outline hunt diagnostic): draws that bound a nonzero USER stencil
// ref, per render pass, plus TOTAL draws per pass (proves whether a pass uses
// RenderMeshes at all). Read by the harness DUMP_OUTLINE command via the bridge below.
std::atomic<uint64_t> gg_dbg_userstencil_draws[RENDERPASS_COUNT] = {};
std::atomic<uint64_t> gg_dbg_total_draws[RENDERPASS_COUNT] = {};
std::atomic<uint64_t> gg_dbg_terrain_tris[RENDERPASS_COUNT][2] = {}; // GGMAX 3.159 (BR-0009): [pass][0 main camera, 1 other]

// GGMAX 2.31: per-MESH draw tracer, read back by the harness WHYNOTDRAWN command.
// Built because a per-object visibility instrument proved insufficient: on the invisible
// collectable pistol it reported "passes every gate, in the visible set" while nothing reached
// the screen, so the loss had to be per-SUBSET or per-PSO-VARIANT — both of which live inside
// batch_flush and are invisible from outside it. Keyed on mesh index because batch_flush IS the
// instancing unit, so `instances` doubles as the answer to "who is this batched with".
// Set gg_dbg_watch_mesh = -1 (the default) to disable; every counter is then untouched.
int gg_dbg_watch_mesh = -1;
std::atomic<uint32_t> gg_dbg_watch_batches[RENDERPASS_COUNT] = {};   // batch_flush reached for this mesh
std::atomic<uint32_t> gg_dbg_watch_instances[RENDERPASS_COUNT] = {}; // instances in those batches
std::atomic<uint32_t> gg_dbg_watch_nobuffer[RENDERPASS_COUNT] = {};  // bailed: mesh generalBuffer invalid
std::atomic<uint32_t> gg_dbg_watch_subsets[RENDERPASS_COUNT] = {};   // subsets considered
std::atomic<uint32_t> gg_dbg_watch_nofilter[RENDERPASS_COUNT] = {};  // subset rejected by filter mask
std::atomic<uint32_t> gg_dbg_watch_nopso[RENDERPASS_COUNT] = {};     // skipped: PSO null/invalid
std::atomic<uint32_t> gg_dbg_watch_draws[RENDERPASS_COUNT] = {};     // draws actually issued
// GGMAX 2.32: the queue-build half of the tracer — every reject between visibleObjects and the
// renderQueue, attributed. GG_Q_SEEN counts encounters; the rest are mutually exclusive outcomes,
// so SEEN == sum(the others) always holds and a violated identity means the tracer itself is wrong.
std::atomic<uint32_t> gg_dbg_watch_q[RENDERPASS_COUNT][GG_Q_COUNT] = {};

// GGMAX 2.08: subsets that took the hair/leaf no-depth-write parity path in the MAIN pass.
// Cumulative. A zero here with the knob on means the rule never matched — the material is not
// double-sided, or not transparent, and the fix would be aimed at the wrong thing.
std::atomic<uint64_t> gg_dbg_nodepthwrite_draws{ 0 };
uint64_t GG_GetNoDepthWriteDrawCount() { return gg_dbg_nodepthwrite_draws.load(std::memory_order_relaxed); }

// GGMAX 2.09: subsets that took the weapon depth-carve path. Zero here while a weapon is on screen
// means the GG_FORCEDEPTH material flag never reached the renderer — check the game side, not the
// pipeline state.
std::atomic<uint64_t> gg_dbg_forcedepth_draws{ 0 };
uint64_t GG_GetForceDepthDrawCount() { return gg_dbg_forcedepth_draws.load(std::memory_order_relaxed); }

// ★ GGMAX BR-0028: WPE particles behind glass. DX11 sorted emitters BETWEEN transparent meshes: its
// RenderMeshes called DrawSoftParticles_Distance(batch distance) before each transparent batch, drawing
// every emitter farther away than that batch first (WickedRepo wiRenderer.cpp ~3546 + 6152, "window,
// particle, window"). DX12/upstream draws ALL emitters after ALL transparents, and transparents write
// depth (DSSTYPE_TRANSPARENT), so an effect under a glass floor failed the depth test over the glass's
// whole footprint and vanished. Same back-to-front rule here: the emitters are sorted far->near once
// (GG_EmitterInterleaveBegin), RenderMeshes' batch_flush draws the ones farther than the batch it is about
// to draw, and DrawSoftParticles draws only those still left (the nearest). WPE only - the legacy gpup
// (.arx) draw stays one batch in customDraw_Transparent (GPUParticles_part0.cpp gpup_draw_bydistance).
int gg_wpe_interleave = 1;
std::atomic<uint64_t> gg_dbg_wpe_interleave_draws{ 0 };	// cumulative emitter draws made BETWEEN transparent batches
uint64_t GG_GetWPEInterleaveDrawCount() { return gg_dbg_wpe_interleave_draws.load(std::memory_order_relaxed); }
namespace
{
	struct GGEmitterInterleave
	{
		const Visibility* vis = nullptr;	// the visibility the order was built for (main camera only)
		void* cmd = nullptr;				// CommandList::internal it was built on
		uint64_t frame = ~0ull;
		bool open = false;					// between Begin and End: RenderMeshes may draw from it
		wi::vector<std::pair<float, uint32_t>> order;	// far -> near: (camera distance + sort bias, visibleEmitters slot)
		wi::vector<uint8_t> drawn;			// per visibleEmitters slot: already drawn between batches
		size_t next = 0;					// first entry of `order` not yet drawn
	};
	GGEmitterInterleave gg_ei;

	// The emitters DrawSoftParticles(distortion = false) would draw - the same test, so nothing is drawn twice
	// and nothing it would skip is drawn here.
	inline bool GG_EmitterDrawsInMainPass(const wi::EmittedParticleSystem& emitter)
	{
		return emitter.shaderType == wi::EmittedParticleSystem::SOFT || emitter.shaderType == wi::EmittedParticleSystem::SOFT_LIGHTING
			|| emitter.shaderType == wi::EmittedParticleSystem::SIMPLE;
	}

	// Draw every not-yet-drawn emitter farther from the camera than `distance` (a transparent batch's distance).
	// Returns true when it drew anything (the caller's PSO / index buffer / stencil-ref trackers are then stale).
	bool GG_EmitterInterleaveDraw(float distance, CommandList cmd)
	{
		const Visibility& vis = *gg_ei.vis;
		bool any = false;
		while (gg_ei.next < gg_ei.order.size())
		{
			if (!(gg_ei.order[gg_ei.next].first > distance))
				break; // sorted far -> near: everything after this is nearer too (DX11: drawn when dist > batch distance)
			const uint32_t slot = gg_ei.order[gg_ei.next].second;
			gg_ei.next++;
			const uint32_t emitterIndex = vis.visibleEmitters[slot];
			const wi::EmittedParticleSystem& emitter = vis.scene->emitters[emitterIndex];
			const MaterialComponent* material = vis.scene->materials.GetComponent(vis.scene->emitters.GetEntity(emitterIndex));
			if (material == nullptr || !GG_EmitterDrawsInMainPass(emitter))
				continue;
			if (!any)
				device->EventBegin("GG WPE interleave (BR-0028)", cmd);
			emitter.Draw(*material, cmd);
			gg_ei.drawn[slot] = 1;
			any = true;
			gg_dbg_wpe_interleave_draws.fetch_add(1, std::memory_order_relaxed);
		}
		if (any)
			device->EventEnd(cmd);
		return any;
	}
}

void GG_EmitterInterleaveBegin(const Visibility& vis, CommandList cmd)
{
	gg_ei.open = false;
	gg_ei.vis = nullptr;
	gg_ei.next = 0;
	gg_ei.order.clear();
	gg_ei.drawn.clear();
	const size_t emitterCount = vis.visibleEmitters.size();
	if (gg_wpe_interleave == 0 || IsWireRender() || emitterCount == 0 || emitterCount >= 0x0000FFFF) // DrawSoftParticles' slot field is 16 bits
		return;
	gg_ei.order.resize(emitterCount);
	gg_ei.drawn.assign(emitterCount, 0);
	for (size_t i = 0; i < emitterCount; ++i)
	{
		// DX11's interleave key (WickedRepo DrawSoftParticles_Init): distance + the .pe's distance_sort_bias, a negative
		// result clamped to 0 (bias < 0) or 1. Full float - batch distances are float too (review: half-float steps are
		// 2-4 units past 2048, enough to put an emitter just behind glass on the wrong side of it).
		const wi::EmittedParticleSystem& emitter = vis.scene->emitters[vis.visibleEmitters[i]];
		float distance = wi::math::Distance(emitter.center, vis.camera->Eye) + emitter.distance_sort_bias;
		if (distance < 0)
			distance = emitter.distance_sort_bias < 0 ? 0.0f : 1.0f;
		gg_ei.order[i] = std::make_pair(distance, (uint32_t)i);
	}
	std::sort(gg_ei.order.begin(), gg_ei.order.end(), [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
		return a.first > b.first || (a.first == b.first && a.second > b.second); });
	gg_ei.vis = &vis;
	gg_ei.cmd = cmd.internal_state;
	gg_ei.frame = device->GetFrameCount();
	gg_ei.open = true;
}

void GG_EmitterInterleaveEnd(CommandList cmd)
{
	(void)cmd;
	gg_ei.open = false; // DrawSoftParticles (same frame, same vis + cmd) now draws only what is left
}

// GGMAX BR-0040: set by DrawShadowmaps around the SUN's RenderMeshes calls only (same thread, so thread_local), read
// by RenderMeshes: 0 = stock shadow rasterizer, 1..3 = the low-resolution slope bias (ObjectRenderingVariant::ggshadowbias).
static thread_local uint32_t gg_sun_shadow_bias_level = 0;
// GGMAX BR-0063 (OldFlak, RAISA droid in Galaxy Network): the 12-09 spot leak fixes (Spotlight Bias Default = slope -0.5, near
// plane min(range/100, 4) - the latter narrows the receiver feather that used to hide acne) put acne contour rings on a curved
// CHARACTER lit at a grazing angle (measured: either knob back to DX11 alone clears them). Characters never make the thin
// walls the leak fixes were for, so a GG CHARACTER object (ObjectComponent::IsGGCharacter, set by GG for ischaracter entities;
// round 2 - round 1 used "skinned", which also caught rigged doors) casts into a SPOT / RECT map with DX11's -4 again. Set by DrawShadowmaps
// around the spot / rect OPAQUE RenderMeshes only (same thread); A/B switch: harness SET_SHADOW_RES charbias 0|1.
static thread_local bool gg_local_opaque_shadow_pass = false;
bool gg_character_shadow_dx11_bias = true;
bool gg_sun_lowres_bias_enable = true;	// BR-0040 A/B switch (harness SET_SHADOW_RES sunbias 0|1): false = stock -4 slope at every resolution
std::atomic<unsigned int> gg_dbg_sun_lowres_bias_draws{ 0 };	// per frame: sun (+ BR-0044 point) shadow draws on a reduced slope variant - since 12-09 this includes every non-terrain sun draw at the level's Sun Shadow Bias step 1-3 (default 3), not only low-res suns
// GGMAX BR-0062: set by DrawShadowmaps around the SPOT / RECT / POINT RenderMeshes calls only (same thread, so thread_local):
// the shadow draws then use the depth-clip-ON twins (ObjectRenderingVariant::gglocalclip, RSTYPE_SHADOW*_GG_LOCALCLIP*).
static thread_local bool gg_shadow_local_clip = false;
bool gg_local_shadow_depthclip = true;	// BR-0062 A/B switch (harness SET_SHADOW_LOCALCLIP 0|1): false = depth clip off for local lights too (pre-BR-0062)
std::atomic<unsigned int> gg_dbg_local_clip_draws{ 0 };		// CUMULATIVE: local light shadow draws that used a depth-clip twin (instrument;
														// cumulative because cached local shadows re-render only on some frames)
std::atomic<unsigned int> gg_dbg_local_clip_fallbacks{ 0 };	// CUMULATIVE: local light shadow draws that fell back to depth clip OFF (twin missing)
// GGMAX 2026-12-08 (Lee, DX11 parity): spot shadow casters culled to 1.5x the light's range sphere (see DrawShadowmaps SPOT).
bool gg_spot_shadow_spherecull = true;	// A/B switch (harness SET_SPOT_SHADOW_SPHERECULL 0|1): false = frustum only (pre-2026-12-08)
std::atomic<unsigned int> gg_dbg_spot_shadow_passes{ 0 };		// CUMULATIVE: spot shadow map passes that ran the caster loop
std::atomic<unsigned int> gg_dbg_spot_shadow_casters{ 0 };		// CUMULATIVE: casters queued into spot shadow passes (opaque + transparent)
std::atomic<unsigned int> gg_dbg_spot_shadow_sphererejects{ 0 };	// CUMULATIVE: frustum-passing casters outside the 1.5x range sphere
																// (counted in both arms; with the cull off they are still queued)
// GGMAX 2026-12-08 (Lee): per-light DOUBLE-SIDED SHADOWS (LightComponent::GG_DOUBLESIDED_SHADOW, GG light panel tickbox, default off).
// Set by DrawShadowmaps around the OPAQUE RenderMeshes call of a SPOT / RECT / POINT light that has the flag (same thread, so
// thread_local, like gg_shadow_local_clip): RenderMeshes then picks cull NONE for every caster, so a single-sided / thin wall
// whose back faces the light still blocks it (default = the material's cull: back faces are not drawn into the shadow map).
// Opaque only: transparent casters keep their own cull (a forced double-sided transparent would tint its shadow twice).
static thread_local bool gg_shadow_force_doublesided = false;
bool gg_light_doublesided_shadows = true;	// A/B switch (harness SET_LIGHT_DSSHADOW_ENABLE 0|1): false = ignore the per-light flag
std::atomic<unsigned int> gg_dbg_ds_shadow_passes{ 0 };	// CUMULATIVE: local light opaque shadow passes drawn with forced double-sided casters
// 2026-12-09 (Lee, TESTPRO2 testpro2 garage door: a thin lit line of sand along the base of a wall in sun). The sun's OBJECT
// casters' slope level, 0..3 = slope -4 / -2 / -1 / -0.5. The -4 push is 4 cascade texels along the light (D3D float-depth
// slope bias), so near the camera (cascade 0 texel ~0.6 units at 2048) the ground within ~1.6 units of a wall's sunny face
// reads as lit. testpro2 at 2048: visible seam columns 371 (level 0) -> 4 (1) -> 1 (2, 3 = noise floor).
//   gg_sun_bias_level_user     = GG's per-level "Sun Shadow Bias" (UI 4..1 = level 0..3), written every frame by the game.
//   BR-0040 resolution level   = 1 at 512, 2 at 256, 3 at 128 (keeps the WORLD push of a 1024 sun), when gg_sun_lowres_bias_enable.
//   effective = max(user, resolution level): the slider is the MINIMUM tightness, and a low-resolution sun keeps the BR-0040
//   level it already ships with (summing them darkened 512-sun demos: Grand Canyon rock-face acne at -1, CORE 6 sweep 12-09).
//   gg_sun_bias_level_override = harness A/B (SET_SHADOW_RES sunlevel <-1..3>), -1 = none.
// Terrain casters stay at level 0 (BR-0048).
int gg_sun_bias_level_override = -1;
uint32_t gg_sun_bias_level_user = 0;
static uint32_t gg_SunShadowBiasLevel(int resolution)
{
	if (gg_sun_bias_level_override >= 0) return (uint32_t)(gg_sun_bias_level_override > 5 ? 5 : gg_sun_bias_level_override);
	if (!gg_sun_lowres_bias_enable) return 0u;	// harness `sunbias 0` = the stock DX11 -4 at every resolution, the level's slider included (A/B only)
	uint32_t res_level = 0;
	if (resolution > 0 && resolution < 1024)
		res_level = resolution >= 512 ? 1u : (resolution >= 256 ? 2u : 3u);
	// BR-0063 round 5: user levels 4..5 (Sun Shadow Bias 5/6 = slope -8 / -16) are LOOSER than stock 0, so the tighter of the two
	// is the resolution level whenever there is one (a 512..128 sun keeps the BR-0040 roof protection); at 1024+ they apply.
	const uint32_t user = gg_sun_bias_level_user > 5 ? 5u : gg_sun_bias_level_user;
	if (user >= 4)
		return res_level > 0 ? res_level : user;
	const uint32_t lv = user > res_level ? user : res_level;
	return lv > 3 ? 3u : lv;
}
// GGMAX BR-0048: terrain chunks cast SUN shadows at the LOD the camera DRAWS them with (object.lod), not the
// per-cascade projected-size LOD of SHADOW_LOD_OVERRIDE (on with Delayed Shadows). A far chunk drawn coarse but cast
// finer (or the reverse) shadows ITSELF wherever the two meshes differ by more than the bias: black blotches on
// distant mountains at a 2048 sun that pop as the camera turns or backs away (the LOD picked is the minimum over
// the cascades the chunk touches). Other objects keep the override. Sun cascades only: spot/point shadows can be
// CACHED for many frames, and a camera-dependent LOD baked into them would go stale as the camera moves (review).
// Harness SET_TERRAINSHADOWLOD 0|1 A/Bs it.
bool gg_terrain_shadow_view_lod = true;
uint32_t gg_dbg_probe_boxes_drawn = 0;          // GGMAX (BR-0052 review): instrument, see wiRenderer.h
uint32_t gg_dbg_probe_boxes_global_skipped = 0;
static inline bool gg_ShadowLODOverrideFor(bool shadow_lod_override, const ObjectComponent& object)
{
	return shadow_lod_override && !(gg_terrain_shadow_view_lod && (object.GetFilterMask() & FILTER_TERRAIN));
}

// GGMAX BR-0044: the same twins for point-light cube shadows, relative to the cube default 256 (no leak there in either
// engine): 256 and up stock, 128 -> slope / 2, 64 -> / 4, lower -> / 8. Set around the point light's RenderMeshes calls.
bool gg_point_lowres_bias_enable = true;	// A/B switch (harness SET_SHADOW_RES pointbias 0|1): false = stock -4 slope at every resolution
// GGMAX 2026-12-09 A/B (harness SET_SHADOW_RES spotbias 0-3): the SPOT / RECT shadow's slope bias level, 0 = stock -4 (DX11),
// 1 / 2 / 3 = -2 / -1 / -0.5 (the BR-0040 twins). On D32 the -4 slope is unclamped: a caster the light sees at a grazing angle
// is pushed back ~4 texels of its own depth run, so a wall's shadow leaks along the wall's base (Galaxy Network SPOT2, light 538).
uint32_t gg_spot_shadow_bias_level = 0;
// GGMAX 2026-12-09 (Lee, Galaxy Network SPOT2): the slope level a SPOT / RECT light with the per-light Double-Sided Shadows
// flag uses for its opaque casters (A/B: harness SET_SHADOW_RES dsbias 0-3). Measured at Lee's pose (light 538, 2048 rect,
// wall met at 11.6 deg): the leak at the wall's base fell 174 -> 114 -> 58 -> 23 over levels 0-3, and four other views of the
// light showed only a trimmed highlight tip on a grazing-lit pipe at level 3. The flag is DX12-only (DX11 culled the back faces
// and had no per-light switch), so no DX11 light changes; unticked lights keep DX11's -4. Point lights are NOT changed yet.
uint32_t gg_ds_shadow_bias_level = 3;
// GGMAX 2026-12-09 (Lee: "separate this bias from the tick ... per-light BIAS value ... default set to the value when the double
// sided shadow is ticked"): the level GG's per-light "Spotlight Bias" = Default resolves to (GG passes it each frame through
// LightComponent::SetShadowBiasLevel; harness SET_SHADOW_RES spotdefbias 0-3). 3 = slope -0.5 = the Double-Sided tick's level.
// DX11 used -4 (level 0) for every spot: a light the user leaves at Default meets the ground tighter than DX11 did.
uint32_t gg_spot_default_bias_level = 3;
// The opaque-caster slope level of one SPOT / RECT shadow pass (single map and RIM strip alike). A light with its own level
// (GG's Spotlight Bias) uses it and the Double-Sided flag only sets cull NONE; a light nobody set keeps the legacy rule.
static inline uint32_t gg_LocalOpaqueShadowBiasLevel(const LightComponent& light, bool doubleSidedPass)
{
	const int own = light.GetShadowBiasLevel();
	if (own >= 0)
		return own > 5 ? 5u : (uint32_t)own; // BR-0063 round 5: 4..5 = Spotlight Bias 5/6 (slope -8 / -16)
	const uint32_t ab = gg_spot_shadow_bias_level > 3 ? 3u : gg_spot_shadow_bias_level;
	const uint32_t ds = gg_ds_shadow_bias_level > 3 ? 3u : gg_ds_shadow_bias_level;
	return (doubleSidedPass && ds > ab) ? ds : ab;
}
// GGMAX 2026-12-09 (Lee, Galaxy Network SPOT2 - a box pushed through the single-sided wall still lets light 538 onto the blue
// wall): the SPOT shadow camera's near plane. The spot depth is reversed-Z perspective over [near, light range] - the far plane
// IS the light range already (DX11 identical: 0.1 .. range) - so a stored depth moves only near/d^2 per world unit at distance d.
// The receiver's feather (shadow_2D_feathered: saturate((stored - receiver) * 65536), DX11's constant) is fixed in DEPTH units,
// so in world units it is d^2 / (65536 * near) wide: ~46 units at 550 with near 0.1 - an occluder closer than that to the surface
// behind it only PARTLY shadows it. The slope-scaled bias push does not depend on near (both sides scale with it).
// > 0 = absolute near in GG units, < 0 = that fraction of the light range (-0.01 = range / 100). Casters nearer the light than
// the near plane are clipped (local shadow maps draw with depth clip ON since BR-0062). A/B: harness SET_SHADOW_RES spotnear.
// 2026-12-09 TEST DEFAULT for Lee's manual check: range / 100 (light 538 = 10 units). Measured at near 10 + slope -0.5: wall
// strip 21.5 -> 5.6, floor glow 35.4 -> 3.2, BUT acne stripes on grazing-lit faces (the old wide feather hid them). Stock = 0.1f.
float gg_spot_shadow_near = -0.01f;
// GGMAX BR-0063 round 5: GG's per-level "Point Shadow Bias" - < 0 = Default (the resolution rule below), 0..5 = the user's slope
// level for every point light's casters (0 = -4, 1..3 = -2 / -1 / -0.5, 4..5 = -8 / -16), combined with the resolution level
// exactly as the sun does (review): the TIGHTER of the two, so a cube face the atlas shrank to 128 / 64 / 32 keeps its BR-0044
// leak protection, and 4..5 apply to faces at 256 and up. Written every frame by GG; GG calls InvalidateLocalShadows on a change.
int gg_point_bias_level_user = -1;
static uint32_t gg_PointShadowBiasLevel(int resolution)
{
	uint32_t res_level = 0;
	if (resolution > 0 && resolution < 256)
		res_level = resolution >= 128 ? 1u : (resolution >= 64 ? 2u : 3u);
	if (gg_point_bias_level_user < 0) return res_level;
	const uint32_t user = gg_point_bias_level_user > 5 ? 5u : (uint32_t)gg_point_bias_level_user;
	if (user >= 4)
		return res_level > 0 ? res_level : user;
	return user > res_level ? user : res_level;
}

// GGMAX 3.179: the plain grid mesh of a terrain chunk that draws a near detail mesh (Scene swaps only mesh_index, meshID stays the chunk's).
// false = the object draws its own mesh, or the plain one has no GPU data.
static bool GG_PlainChunkMesh(const Scene& scene, const ObjectComponent& object, uint32_t& mesh_index)
{
	const size_t plain = scene.meshes.GetIndex(object.meshID);
	if (plain >= scene.meshes.GetCount() || (uint32_t)plain == object.mesh_index || !scene.meshes[plain].generalBuffer.IsValid()) return false;
	mesh_index = (uint32_t)plain;
	return true;
}

void RenderMeshes(
	const Visibility& vis,
	const RenderQueue& renderQueue,
	RENDERPASS renderPass,
	uint32_t filterMask,
	CommandList cmd,
	uint32_t flags = 0,
	uint32_t camera_count = 1,
	const Frustum* gg_frusta = nullptr // GGMAX 3.180: one per camera, for the terrain tile cull (null = tiled meshes draw whole)
)
{
	if (renderQueue.empty())
		return;

	device->EventBegin("RenderMeshes", cmd);

	RenderPassInfo renderpass_info = device->GetRenderPassInfo(cmd);

	// GGMAX 3.121: Super Quick Objects is a per-LEVEL performance setting. A list drawing with its own frame
	// constants (GG_SetFrameCBOverride - the Object Library live preview) is a product shot of ONE item and
	// renders every material in full, whatever the level behind it has ticked.
	const int gg_sq_objects = GG_HasFrameCBOverride(cmd) ? 0 : gg_super_quick_objects;
	// GGMAX 3.164: terrain triplanar on the main camera (not under an override list, not with Super Quick on)
	// (review 3.164: and only when its pixel shader LOADED - CreatePipelineState's refusal path leaves a PSO that still reads
	// IsValid(), so the selection's fallback could not see a failed compile)
	const bool gg_tp_on = wi::terrain::gg_triplanar_enable != 0 && !GG_HasFrameCBOverride(cmd) && gg_sq_objects == 0
		&& shaders[PSTYPE_OBJECT_GG_TERRAIN_TRIPLANAR].IsValid();
	// GGMAX 3.121: and no distance fade - Object Detail Distance is a per-LEVEL cap written into every
	// object's draw_distance, and from the preview camera the backdrop sits 21200 units out (a 20000 cap
	// dithered holes in it, below ~14000 culled it) and a large item ~8800. DrawScene skips its fade cull
	// for the same list. Transparency still dithers.
	const bool gg_no_fade = GG_HasFrameCBOverride(cmd);

	const bool tessellation =
		(flags & DRAWSCENE_TESSELLATION) &&
		GetTessellationEnabled() &&
		device->CheckCapability(GraphicsDeviceCapability::TESSELLATION)
		;
	const bool skip_planareflection_objects = flags & DRAWSCENE_SKIP_PLANAR_REFLECTION_OBJECTS;
	const bool wireframe_overlay = flags & DRAWSCENE_WIREFRAME_OVERLAY;

	// Do we need to compute a light mask for this pass on the CPU?
	const bool forwardLightmaskRequest =
		renderPass == RENDERPASS_ENVMAPCAPTURE ||
		renderPass == RENDERPASS_VOXELIZE;

	const bool shadowRendering = renderPass == RENDERPASS_SHADOW;

	const bool mesh_shader = IsMeshShaderAllowed() &&
		(renderPass == RENDERPASS_PREPASS || renderPass == RENDERPASS_PREPASS_DEPTHONLY || renderPass == RENDERPASS_MAIN || renderPass == RENDERPASS_SHADOW || renderPass == RENDERPASS_RAINBLOCKER);

	// Pre-allocate space for all the instances in GPU-buffer:
	const size_t alloc_size = renderQueue.size() * camera_count * sizeof(ShaderMeshInstancePointer);
	const GraphicsDevice::GPUAllocation instances = device->AllocateGPU(alloc_size, cmd);
	const int instanceBufferDescriptorIndex = device->GetDescriptorIndex(&instances.buffer, SubresourceType::SRV);

	// This will correspond to a single draw call
	//	It's used to render multiple instances of a single mesh
	struct InstancedBatch
	{
		uint32_t meshIndex = ~0u;
		uint32_t instanceCount = 0;
		uint32_t dataOffset = 0;
		uint8_t userStencilRefOverride = 0;
		bool forceAlphatestForDithering = false;
		uint8_t lod = 0;
		bool gg_terrain = false; // GGMAX 3.159 (BR-0009): a wiTerrain chunk batch (gg_dbg_terrain_tris)
		bool gg_character = false; // GGMAX BR-0063: a GG character object in a spot / rect opaque shadow pass - DX11's slope bias
		float gg_distance = 0; // GGMAX BR-0028: the batch's first (= farthest, transparent sort) instance distance, full float
		uint32_t gg_object = ~0u; // GGMAX 3.180: the one object of a tiled mesh's batch, and the camera of each of its instances
		uint32_t gg_cam_count = 0;
		uint8_t gg_cams[16] = {};
		AABB aabb;
	} instancedBatch = {};

	uint32_t prev_stencilref = STENCILREF_DEFAULT;
	device->BindStencilRef(prev_stencilref, cmd);

	IndexBufferFormat prev_ibformat = IndexBufferFormat::UINT16;
	const void* prev_ib_internal = nullptr;

	// GGMAX BR-0028: the main-camera, non-foreground transparent list interleaves WPE emitters (see GG_EmitterInterleaveBegin)
	const bool gg_wpe_interleave_here = gg_ei.open && renderPass == RENDERPASS_MAIN && (flags & DRAWSCENE_TRANSPARENT)
		&& !(flags & DRAWSCENE_FOREGROUND_ONLY) && gg_ei.vis == &vis && gg_ei.cmd == cmd.internal_state
		&& gg_ei.frame == device->GetFrameCount();

	// This will be called every time we start a new draw call:
	auto batch_flush = [&]()
	{
		if (instancedBatch.instanceCount == 0)
			return;
		// GGMAX 2.31: per-mesh DRAW TRACER. Answers "is the draw actually issued?" from inside the
		// only place that knows — replicating the PSO cache key harness-side would be guesswork.
		// Watching by MESH index (not object) because batch_flush IS the instancing unit, so the
		// same counters also report how many instances shared the batch.
		// Zero cost when gg_dbg_watch_mesh is -1, which is its default.
		const bool ggWatch = (gg_dbg_watch_mesh >= 0)
			&& ((int)instancedBatch.meshIndex == gg_dbg_watch_mesh)
			&& (renderPass < RENDERPASS_COUNT);
		if (ggWatch)
		{
			gg_dbg_watch_batches[renderPass].fetch_add(1, std::memory_order_relaxed);
			gg_dbg_watch_instances[renderPass].fetch_add(instancedBatch.instanceCount, std::memory_order_relaxed);
		}
		const MeshComponent& mesh = vis.scene->meshes[instancedBatch.meshIndex];
		if (!mesh.generalBuffer.IsValid())
		{
			if (ggWatch) gg_dbg_watch_nobuffer[renderPass].fetch_add(1, std::memory_order_relaxed);
			return;
		}

		// GGMAX BR-0028: emitters farther than this transparent batch draw before it (DX11 order). The emitter draw
		// binds its own PSO / shading rate / CB slot 4 / t0-t3 - every subset below rebinds PSO, shading rate and push
		// constants; the index buffer and stencil ref are tracked, so drop the trackers.
		// ⚠ Not before a batch drawn with a custom-shader PSO that has no vertex or mesh shader (the GG Glass / Water
		// Object shells, CustomShaders.cpp, PS only): if D3D12 refuses such a PSO the device keeps the PREVIOUS
		// pipeline bound, which must not be the particle one. Those emitters wait for the next batch / DrawSoftParticles.
		if (gg_wpe_interleave_here)
		{
			bool gg_shell = false;
			uint32_t gg_first = 0, gg_last = 0;
			mesh.GetLODSubsetRange(instancedBatch.lod, gg_first, gg_last);
			for (uint32_t s = gg_first; s < gg_last && !gg_shell; ++s)
			{
				const uint32_t mi = mesh.subsets[s].materialIndex;
				if (mi >= vis.scene->materials.GetCount())
					continue;
				const int cs = vis.scene->materials[mi].customShaderID;
				if (cs >= 0 && cs < (int)customShaders.size() && !customShaders[cs].ggStockPipeline && customShaders[cs].ggStockPS == nullptr)
				{
					const PipelineStateDesc& d = customShaders[cs].pso[RENDERPASS_MAIN].desc;
					gg_shell = d.vs == nullptr && d.ms == nullptr;
				}
			}
			if (!gg_shell && GG_EmitterInterleaveDraw(instancedBatch.gg_distance, cmd))
			{
				prev_ib_internal = nullptr;
				device->BindStencilRef(prev_stencilref, cmd);
			}
		}

		const bool forceAlphaTestForDithering = instancedBatch.forceAlphatestForDithering != 0;
		const uint8_t userStencilRefOverride = instancedBatch.userStencilRefOverride;

		const float tessF = mesh.GetTessellationFactor();
		const bool tessellatorRequested = tessF > 0 && tessellation;
		const bool meshShaderRequested = !tessellatorRequested && mesh_shader && mesh.vb_clu.IsValid();
		const bool wireframe = wireframe_overlay || (IsWireRender() && GetWireframeMode() != WIREFRAME_OVERLAY);

		// Notes on provoking index buffer:
		//	Normally it's used for primitiveID generation, so it would be only used in PREPASS
		//	PREPASS_DEPTHONLY doesn't use separate shader variants, so it will also use provoking index buffer
		//	RENDERPASS_MAIN requires it to fix depth mismatch only on Intel GPU between prepass and color passes
		//	tessellation requires it to match same primitive order between prepass and color pass to have exact same tessellation
		const bool provokingIBRequired =
			!wireframe && (
				renderPass == RENDERPASS_PREPASS ||
				renderPass == RENDERPASS_PREPASS_DEPTHONLY ||
				renderPass == RENDERPASS_MAIN ||
				tessellatorRequested
			);

		if (forwardLightmaskRequest)
		{
			ForwardEntityMaskCB cb = ForwardEntityCullingCPU(vis, instancedBatch.aabb, renderPass);
			device->BindDynamicConstantBuffer(cb, CB_GETBINDSLOT(ForwardEntityMaskCB), cmd);
		}

		uint32_t first_subset = 0;
		uint32_t last_subset = 0;
		mesh.GetLODSubsetRange(instancedBatch.lod, first_subset, last_subset);
		for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
		{
			const MeshComponent::MeshSubset& subset = mesh.subsets[subsetIndex];
			if (subset.indexCount == 0 || subset.materialIndex >= vis.scene->materials.GetCount())
				continue;
			const MaterialComponent& material = vis.scene->materials[subset.materialIndex];

			if (skip_planareflection_objects && material.HasPlanarReflection())
				continue;

			// GGMAX BR-0061: Lua SetWeaponArmsVisible(1,...) hides the first-person weapon set (DX11 parity).
			// BR-0061b: keyed on GG_WEAPONSHADER (DX11 SHADERTYPE_WEAPON, DX11 wiRenderer.cpp:3682), not GG_FORCEDEPTH.
			if (gg_hide_weapons && material.IsWeaponShader())
			{
				gg_dbg_hideweapon_skips.fetch_add(1, std::memory_order_relaxed);
				continue;
			}

			bool subsetRenderable = filterMask & material.GetFilterMask();

			if (shadowRendering)
			{
				subsetRenderable = subsetRenderable && material.IsCastingShadow();
			}

			if (material.IsCoplanarBlending())
			{
				if (
					renderPass == RENDERPASS_PREPASS ||
					renderPass == RENDERPASS_SHADOW ||
					renderPass == RENDERPASS_RAINBLOCKER
					)
				{
					// coplanar blending can be skipped from these passes
					continue;
				}
				if (renderPass == RENDERPASS_MAIN)
				{
					// coplanar blending will be rendered in opaque main pass only
					subsetRenderable = filterMask & FILTER_OPAQUE;
				}
			}

			if (ggWatch) gg_dbg_watch_subsets[renderPass].fetch_add(1, std::memory_order_relaxed);

			if (!subsetRenderable)
			{
				// GGMAX 2.31: the per-SUBSET reject — a material whose filter mask does not
				// intersect this pass's. Distinct from every per-OBJECT cull, and the reason a
				// per-object instrument can report "DRAWN" while nothing reaches the screen.
				if (ggWatch) gg_dbg_watch_nofilter[renderPass].fetch_add(1, std::memory_order_relaxed);
				continue;
			}

			// GGMAX 2.09: the transparent Z-prepass DrawScene that RenderPath3D adds exists solely for
			// the SOLID carve materials (the first-person weapon and the other DisableObjectZDepth
			// objects). Every other transparent must stay out of the prepass, or glass, water, smoke
			// and foliage would start writing depth there and occlude the world behind them.
			if (renderPass == RENDERPASS_PREPASS && (material.GetFilterMask() & FILTER_TRANSPARENT)
				&& !material.IsForceDepth())
			{
				continue;
			}

			const PipelineState* pso = nullptr;
			const PipelineState* pso_backside = nullptr; // only when separate backside rendering is required (transparent doublesided)
			bool gg_backside_last = false; // GGMAX 3.185, see gg_weapon_front_first
			{
				if (wireframe && renderPass != RENDERPASS_ENVMAPCAPTURE)
				{
					switch (renderPass)
					{
					case RENDERPASS_MAIN:
						if (meshShaderRequested)
						{
							pso = &PSO_object_wire_mesh_shader;
						}
						else
						{
							pso = tessellatorRequested ? &PSO_object_wire_tessellation : &PSO_object_wire;
						}
						break;
					default:
						break;
					}
				}
				else if (material.customShaderID >= 0 && material.customShaderID < (int)customShaders.size()
					&& !customShaders[material.customShaderID].ggStockPipeline)
				{
					const CustomShader& customShader = customShaders[material.customShaderID];
					if (filterMask & customShader.filterMask)
					{
						if (customShader.ggStockPS != nullptr)
						{
							// GGMAX BR-0027: stock object pipeline + the custom pixel shader, MAIN only (see CustomShader)
							if (renderPass == RENDERPASS_MAIN)
							{
								ObjectRenderingVariant variant = {};
								variant.bits.renderpass = RENDERPASS_MAIN;
								variant.bits.shadertype = MaterialComponent::SHADERTYPE_PBR;
								variant.bits.blendmode = BLENDMODE_ALPHA;
								variant.bits.cullmode = (uint32_t)CullMode::BACK;
								variant.bits.sample_count = renderpass_info.sample_count;
								pso = GG_GetCustomPSPipeline(material.customShaderID, customShader, GetObjectPSO(variant), variant.value);
							}
						}
						else
						{
							pso = &customShader.pso[renderPass];
							// GGMAX BR-0028 follow-up (review 11-13): a PS-only shell (GG Glass / Water Object, no VS or MS)
							// draws with whatever pipeline is still bound when D3D12 refuses it; in the Water Bake under-water
							// pre-draw that can be a COMPUTE pipeline or none (it may be the first batch) - so not there.
							if ((flags & DRAWSCENE_GG_BELOW_WATER) && pso->desc.vs == nullptr && pso->desc.ms == nullptr)
								continue;
						}
					}
				}
				else
				{
					ObjectRenderingVariant variant = {};
					variant.bits.renderpass = renderPass;

					// ★★★ GGMAX 3.31: Super Quick Objects.
					//
					// Collapse the expensive material permutations onto base PBR. POM raymarches the
					// heightfield per shaded pixel; planar reflection samples a whole reflection buffer;
					// anisotropic, clearcoat and cloth each add BRDF lobes. Base PBR keeps the object lit
					// and textured, so the loss is the effect rather than the surface.
					//
					// ★ Base PBR is precompiled by LoadShaders for every renderpass/blend/cull combination,
					// so this substitution can never miss a PSO or stall on a lazy bind-time compile - the
					// one thing that would turn an optimisation into a hitch.
					//
					// ⚠ UNLIT and WATER are left alone. UNLIT is already CHEAPER than PBR, so forcing it
					// would be slower AND would light something deliberately unlit; WATER would stop
					// reading as water. CARTOON and TERRAINBLENDED are art, not cost.
					// ★★★ GGMAX BR-0008: a custom shader flagged ggStockPipeline (GG's "Tree Animate Doublesided",
					// customShaderID 1) also lands here. DX11 built its pipelines with AddPipelineDesc(PBR, OPAQUE,
					// DOUBLESIDED) and swapped only the vertex shader; the DX12 API has no AddPipelineDesc, so GG's
					// port registered vertex-shader-only shells (no pixel shader, depth disabled) and every mesh set
					// to the shader drew NOTHING - no colour, no depth, no shadow (tester trees vanished). Its DX12
					// vertex shader is the stock one anyway (the sway comes from the engine wind, GG 3.58b), so the
					// stock pipeline with DX11's three forced choices is the whole shader.
					const bool ggStockCustom = material.customShaderID >= 0 && material.customShaderID < (int)customShaders.size()
						&& customShaders[material.customShaderID].ggStockPipeline;
					uint32_t ggShaderType = ggStockCustom ? (uint32_t)MaterialComponent::SHADERTYPE_PBR : material.shaderType;
					uint32_t ggTessellation = tessellatorRequested;
					if (gg_sq_objects != 0)
					{
						switch (ggShaderType)
						{
						case MaterialComponent::SHADERTYPE_PBR_PLANARREFLECTION:
						case MaterialComponent::SHADERTYPE_PBR_PARALLAXOCCLUSIONMAPPING:
						case MaterialComponent::SHADERTYPE_PBR_ANISOTROPIC:
						case MaterialComponent::SHADERTYPE_PBR_CLOTH:
						case MaterialComponent::SHADERTYPE_PBR_CLEARCOAT:
						case MaterialComponent::SHADERTYPE_PBR_CLOTH_CLEARCOAT:
						case MaterialComponent::SHADERTYPE_INTERIORMAPPING:
							ggShaderType = MaterialComponent::SHADERTYPE_PBR;
							break;
						default:
							break;
						}
						ggTessellation = 0; // displacement tessellation is pure added vertex work
					}

					variant.bits.shadertype = ggShaderType;
					variant.bits.blendmode = ggStockCustom ? (uint32_t)BLENDMODE_OPAQUE : material.GetBlendMode();
					variant.bits.cullmode = (ggStockCustom || mesh.IsDoubleSided() || material.IsDoubleSided() || (shadowRendering && (mesh.IsDoubleSidedShadow() || gg_shadow_force_doublesided))) ? (uint32_t)CullMode::NONE : (uint32_t)CullMode::BACK; // GGMAX 2026-12-08: + per-light double-sided shadows
					variant.bits.tessellation = ggTessellation;
					variant.bits.alphatest = material.IsAlphaTestEnabled() || forceAlphaTestForDithering;
					variant.bits.sample_count = renderpass_info.sample_count;
					variant.bits.mesh_shader = meshShaderRequested;

					// ★★★ GGMAX 3.34: pick the Super Quick rung, if one applies to this draw.
					//
					// Opaque MAIN base-PBR only - see the pipeline-build gate in LoadShaders, which this
					// condition has to mirror exactly. Everything else falls through to stock.
					//
					// ★ The fallback is load-bearing. Object PSOs compile lazily at bind time
					// (gg_pso_lazy_object), so for the first frames after the box is ticked the rung's
					// pipeline is not valid yet - and a null PSO here does not draw wrong, it drops the
					// draw SILENTLY (the 2.31 failure mode: no mesh, perfect shadow). Reverting to
					// ggsuperquick = 0 for those frames costs nothing and cannot show a hole.
					if (gg_sq_objects > 0
						&& renderPass == RENDERPASS_MAIN
						&& variant.bits.blendmode == BLENDMODE_OPAQUE
						&& ggShaderType == (uint32_t)MaterialComponent::SHADERTYPE_PBR
						&& !meshShaderRequested
						&& ggTessellation == 0)
					{
						variant.bits.ggsuperquick = (uint32_t)std::min(gg_sq_objects, 3);
						pso = GetObjectPSO(variant);
						if (pso == nullptr || !pso->IsValid())
						{
							variant.bits.ggsuperquick = 0;
							pso = GetObjectPSO(variant);
						}
					}
					else if (gg_tp_on
						&& instancedBatch.gg_terrain
						&& renderPass == RENDERPASS_MAIN
						&& (flags & DRAWSCENE_MAINCAMERA)
						&& variant.bits.blendmode == BLENDMODE_OPAQUE
						&& ggShaderType == (uint32_t)MaterialComponent::SHADERTYPE_PBR
						&& !meshShaderRequested
						&& ggTessellation == 0)
					{
						// GGMAX 3.164: terrain triplanar - mirrors the PSO build gate; stock while it compiles (a null PSO
						// would drop the chunk silently, the 2.31 failure mode)
						variant.bits.ggterrain = 1;
						pso = GetObjectPSO(variant);
						if (pso == nullptr || !pso->IsValid())
						{
							variant.bits.ggterrain = 0;
							pso = GetObjectPSO(variant);
							wi::terrain::gg_triplanar_fallbacks.fetch_add(1, std::memory_order_relaxed);
						}
						else
						{
							wi::terrain::gg_triplanar_draws.fetch_add(1, std::memory_order_relaxed);
						}
					}
					else if (shadowRendering && gg_shadow_local_clip)
					{
						// GGMAX BR-0062: a SPOT / RECT / POINT light's shadow - the depth-clip-ON twin (DX11 parity), with the
						// BR-0044 low-res bias level when one is set (not for terrain chunks, as below). Fallback order keeps the
						// depth clip first: (level, clip) -> (0, clip) -> (level, no clip) -> (0, no clip) = stock.
						// BR-0063: characters = DX11 -4, or the light's own level when that is STRONGER (round 5: Spotlight Bias 5/6 = 4..5)
						const uint32_t gg_lvl = instancedBatch.gg_terrain ? 0u
							: (instancedBatch.gg_character ? (gg_sun_shadow_bias_level >= 4 ? gg_sun_shadow_bias_level : 0u) : gg_sun_shadow_bias_level);
						const uint32_t gg_try[4][2] = { { gg_lvl, 1u }, { 0u, 1u }, { gg_lvl, 0u }, { 0u, 0u } };
						for (const auto& gg_t : gg_try)
						{
							variant.bits.ggshadowbias = gg_t[0];
							variant.bits.gglocalclip = gg_t[1];
							pso = GetObjectPSO(variant);
							if (pso != nullptr && pso->IsValid())
								break;
						}
						if (variant.bits.gglocalclip)
							gg_dbg_local_clip_draws.fetch_add(1, std::memory_order_relaxed);
						else
							gg_dbg_local_clip_fallbacks.fetch_add(1, std::memory_order_relaxed);
						if (variant.bits.ggshadowbias != 0)
							gg_dbg_sun_lowres_bias_draws.fetch_add(1, std::memory_order_relaxed); // BR-0044 point draws counted as before
					}
					else if (shadowRendering && gg_sun_shadow_bias_level > 0 && !instancedBatch.gg_terrain && !instancedBatch.gg_character)
					{
						// GGMAX BR-0040: the sun at a low shadow resolution - the low-res slope bias twin, stock while missing.
						// NOT terrain chunks: the open ground self-shadows, and at 128 the 1024-sized bias left it blotchy
						// and ~8 levels darker in Aztec (measured); terrain never makes a roof, so it keeps the stock bias.
						variant.bits.ggshadowbias = gg_sun_shadow_bias_level;
						pso = GetObjectPSO(variant);
						if (pso == nullptr || !pso->IsValid())
						{
							variant.bits.ggshadowbias = 0;
							pso = GetObjectPSO(variant);
						}
						else
						{
							gg_dbg_sun_lowres_bias_draws.fetch_add(1, std::memory_order_relaxed);
						}
					}
					else
					{
						pso = GetObjectPSO(variant);
					}
					// GGMAX 2.09: remember the cull mode as a VALUE, never the PipelineState* .
					// wi::unordered_map is ska::flat_hash_map (open addressing, wiUnorderedMap.h), so a
					// later GetObjectPSO whose operator[] rehashes INVALIDATES every element pointer —
					// caching `pso` across the lookups below would dangle. Re-look-up in the fallbacks.
					const uint32_t gg_cullmode_stock = variant.bits.cullmode;

					// GGMAX 2.09: FIRST-PERSON WEAPON DEPTH CARVE — the DX11 fork's BLENDMODE_FORCEDEPTH.
					//
					// Checked BEFORE the 2.08 hair rule on purpose: a weapon material is transparent AND
					// double-sided, so it satisfies both, and a subset can only be in one depth mode.
					//
					// The carve is split across two passes, which is NOT how DX11 did it — see the
					// RENDERPASS_MAIN branch below for why the split is necessary rather than incidental:
					//   Z-PREPASS  back faces, DSSTYPE_WRITEONLY (depth write, compare ALWAYS) — stamps
					//              the weapon's own far surface over whatever the world wrote.
					//   MAIN       back faces, DSSTYPE_FORCEDEPTH_FILL (colour only, no depth write) to
					//              shade what the stamp uncovered, then front faces with the ordinary
					//              transparent state, testing against the stamp rather than against the
					//              wall the player is standing in.
					// Net effect: world geometry can never clip the weapon, but the weapon still
					// self-occludes correctly. This is why the material has to be in the TRANSPARENT pass —
					// the carve must land after the world's opaque depth, or the opaque main pass would
					// simply overwrite it.
					const bool gg_carve_material =
						gg_weapon_forcedepth &&
						(filterMask & FILTER_TRANSPARENT) &&
						variant.bits.blendmode != BLENDMODE_OPAQUE &&
						material.IsForceDepth();
					if (gg_carve_material && renderPass == RENDERPASS_PREPASS)
					{
						// The Z-prepass half: one draw, back faces, same ALWAYS stamp. This is what puts
						// the weapon back in front of GPU occlusion queries, the light-shaft sun cutout,
						// velocity reconstruction and SSAO — all of which read the prepass and would
						// otherwise behave as though the weapon did not exist. DX11 used its FORCEDEPTH
						// BACKSIDE pipeline here for the same reason.
						variant.bits.ggdepthmode = GGDEPTHMODE_FORCEDEPTH;
						variant.bits.cullmode = (uint32_t)CullMode::FRONT;
						pso = GetObjectPSO(variant);
						pso_backside = nullptr;
					}
					else if (gg_carve_material && renderPass == RENDERPASS_MAIN)
					{
						// TWO draws, but NEITHER of them writes depth here — the depth stamp happens in
						// the Z-prepass above, and that separation is load-bearing.
						//
						// DX11 stamped in this pass, but its two halves were two FULL LOOPS over the
						// batch list (iDoubleRender), so every FORCEDEPTH mesh stamped before ANY of them
						// drew. Mapping the pair onto (pso_backside, pso) makes the two draws adjacent
						// PER SUBSET instead, which breaks mutual occlusion between the several
						// FORCEDEPTH meshes: the gun's ALWAYS stamp wiped the depth the glove had already
						// written and the grip rendered on top of the hand holding it. Measured in an
						// A/B, not theorised. Moving the stamp to the prepass restores "all stamps before
						// all draws" structurally, for free, because a pass boundary enforces it.
						//
						// pso_backside is the back-face COLOUR fill (compare ALWAYS, depth write OFF).
						// DX11 got this for free — its stamp pass wrote colour as well as depth. It is
						// needed because the opaque main pass runs DSSTYPE_DEPTHREADEQUAL: any world
						// pixel whose depth the prepass stamp overwrote fails the EQUAL test and is
						// never shaded, so wherever back-face coverage exceeds front-face coverage
						// (barrel bores, open cuffs, single-sided sights) the pixel would keep the clear
						// value — a black hole. Depth write OFF is what keeps it from re-introducing the
						// grip-over-glove wipe.
						variant.bits.ggdepthmode = GGDEPTHMODE_FORCEDEPTH_FILL;
						variant.bits.cullmode = (uint32_t)CullMode::FRONT;	// back faces
						pso_backside = GetObjectPSO(variant);
						variant.bits.ggdepthmode = GGDEPTHMODE_STOCK;
						variant.bits.cullmode = (uint32_t)CullMode::BACK;	// front faces: the visible weapon
						pso = GetObjectPSO(variant);
						if (pso == nullptr || !pso->IsValid())
						{
							// Lazy object PSOs may not have compiled this permutation yet.
							variant.bits.cullmode = gg_cullmode_stock;
							pso = GetObjectPSO(variant);
							pso_backside = nullptr;
						}
						else
						{
							if (pso_backside != nullptr && !pso_backside->IsValid()) pso_backside = nullptr;
							if (gg_weapon_front_first == 2) pso_backside = nullptr;
							gg_backside_last = gg_weapon_front_first == 1;
							gg_dbg_forcedepth_draws.fetch_add(1, std::memory_order_relaxed);
						}
					}
					// GGMAX 2.09: `!material.IsForceDepth()` is deliberately part of the CONDITION, not
					// just an else-of-the-carve. A weapon material is transparent and double-sided, so
					// with the carve knob OFF it would otherwise fall into the hair rule and render with
					// NO depth write at all — which is neither the DX11 behaviour nor the DX12 one, so
					// `SET_WEAPONDEPTH 0` would not actually revert to anything real.
					else if ((filterMask & FILTER_TRANSPARENT) && variant.bits.cullmode == (uint32_t)CullMode::NONE
						&& !material.IsForceDepth())
					{
						// GGMAX 2.08: DX11 parity for double-sided transparent geometry (hair, leaves).
						// See gg_transparent_doublesided_nodepthwrite for why depth write has to go.
						// Upstream draws back faces (cull FRONT) and then BOTH faces (cull NONE), which
						// blends every back face twice; the DX11 fork drew back faces and then FRONT
						// faces only. Match the fork: each face is blended exactly once, and neither
						// pass writes depth, so the strands behind survive.
						// The blendmode guard is load-bearing, not belt-and-braces: GetObjectPSO indexes an
						// unordered_map with operator[], so asking for a permutation LoadShaders never built
						// would INSERT from a render thread. Only MAIN + a transparent blend mode + cull
						// BACK/FRONT exist with nodepthwrite=1, so only ask for exactly those.
						if (gg_transparent_doublesided_nodepthwrite && renderPass == RENDERPASS_MAIN &&
							variant.bits.blendmode != BLENDMODE_OPAQUE)
						{
							gg_dbg_nodepthwrite_draws.fetch_add(1, std::memory_order_relaxed);
							variant.bits.ggdepthmode = GGDEPTHMODE_NODEPTHWRITE;
							variant.bits.cullmode = (uint32_t)CullMode::BACK;	// front faces
							pso = GetObjectPSO(variant);
							variant.bits.cullmode = (uint32_t)CullMode::FRONT;	// back faces
							pso_backside = GetObjectPSO(variant);
							// If either pipeline has not finished compiling yet (lazy object PSOs), fall
							// back to the upstream pair for this frame rather than dropping the draw.
							if (pso == nullptr || !pso->IsValid() || pso_backside == nullptr || !pso_backside->IsValid())
							{
								variant.bits.ggdepthmode = GGDEPTHMODE_STOCK;
								variant.bits.cullmode = gg_cullmode_stock;
								pso = GetObjectPSO(variant);
								variant.bits.cullmode = (uint32_t)CullMode::FRONT;
								pso_backside = GetObjectPSO(variant);
							}
						}
						else
						{
							variant.bits.cullmode = (uint32_t)CullMode::FRONT;
							pso_backside = GetObjectPSO(variant);
							if (variant.bits.ggshadowbias != 0 && (pso_backside == nullptr || !pso_backside->IsValid()))
							{
								variant.bits.ggshadowbias = 0; // GGMAX BR-0040: stock twin while the low-res one is missing
								pso_backside = GetObjectPSO(variant);
							}
							if (variant.bits.gglocalclip != 0 && (pso_backside == nullptr || !pso_backside->IsValid()))
							{
								variant.bits.gglocalclip = 0; // GGMAX BR-0062: depth-clip-off twin while the local one is missing
								pso_backside = GetObjectPSO(variant);
							}
						}
					}
				}
			}

			if (pso == nullptr || !pso->IsValid())
			{
				// GGMAX 2.31: the SILENT draw skip. A missing or not-yet-valid PSO variant drops
				// the draw with no error anywhere, and it is per-RENDERPASS — MAIN can be missing
				// while SHADOW is resident, which renders as "no mesh, perfect shadow".
				if (ggWatch) gg_dbg_watch_nopso[renderPass].fetch_add(1, std::memory_order_relaxed);
				continue; // This can happen if the pipeline compilation was not completed for this draw yet
			}
			if (ggWatch) gg_dbg_watch_draws[renderPass].fetch_add(1, std::memory_order_relaxed);

			const bool meshShaderPSO = pso->desc.ms != nullptr;
			STENCILREF engineStencilRef = material.engineStencilRef;
			uint8_t userStencilRef = userStencilRefOverride > 0 ? userStencilRefOverride : material.userStencilRef;
			uint32_t stencilRef = CombineStencilrefs(engineStencilRef, userStencilRef);
			// GGMAX 2026-08-05 (outline hunt diagnostic): count draws that actually bind a
			// nonzero USER stencil ref, split by render pass. The selection-outline mask
			// reads these bits back; a zero counter here with objects carrying
			// userStencilRef means the ref is lost between the component and the draw.
			if (renderPass < RENDERPASS_COUNT)
			{
				extern std::atomic<uint64_t> gg_dbg_userstencil_draws[RENDERPASS_COUNT];
				extern std::atomic<uint64_t> gg_dbg_total_draws[RENDERPASS_COUNT];
				gg_dbg_total_draws[renderPass].fetch_add(1, std::memory_order_relaxed);
				if (userStencilRef != 0) gg_dbg_userstencil_draws[renderPass].fetch_add(1, std::memory_order_relaxed);
			}
			if (stencilRef != prev_stencilref)
			{
				prev_stencilref = stencilRef;
				device->BindStencilRef(stencilRef, cmd);
			}

			// Note: the mesh.generalBuffer can be either a standalone allocated buffer, or a suballocated one (to reduce index buffer switching)
			// GGMAX 3.159 (BR-0009 m1): the index views of a mesh with a SharedTopology live in the shared buffer -
			// GetTopology*() return the mesh's own buffer/allocation for every other mesh (stock).
			const wi::allocator::PageAllocator::Allocation& gg_topoAlloc = mesh.GetTopologyAllocation();
			const GPUBuffer* ib = gg_topoAlloc.IsValid() ? &mesh.GetTopologyAlias() : &mesh.GetTopologyBuffer();
			const IndexBufferFormat ibformat = provokingIBRequired ? mesh.GetProvokingIndexFormat() : mesh.GetIndexFormat();
			const void* ibinternal = ib->internal_state.get();

			if (!meshShaderPSO && (prev_ib_internal != ibinternal || prev_ibformat != ibformat))
			{
				prev_ib_internal = ibinternal;
				prev_ibformat = ibformat;
				device->BindIndexBuffer(ib, ibformat, 0, cmd);
			}

			if (
				renderPass != RENDERPASS_PREPASS &&
				renderPass != RENDERPASS_PREPASS_DEPTHONLY &&
				renderPass != RENDERPASS_VOXELIZE
				)
			{
				// depth only alpha test will be full res
				device->BindShadingRate(material.shadingRate, cmd);
			}

			ObjectPushConstants push;
			push.geometryIndex = mesh.geometryOffset + subsetIndex;
			push.materialIndex = subset.materialIndex;
			push.instances = instanceBufferDescriptorIndex;
			push.instance_offset = (uint)instancedBatch.dataOffset;
			assert(material.cached_wrapSampler >= 0 && material.cached_wrapSampler < 256);
			assert(material.cached_clampSampler >= 0 && material.cached_clampSampler < 256);
			push.wrapSamplerIndex = material.cached_wrapSampler;
			push.clampSamplerIndex = material.cached_clampSampler;

			const MeshComponent::BufferView& ibv = provokingIBRequired ? mesh.ib_provoke : mesh.ib;
			const size_t ib_stride = provokingIBRequired ? mesh.GetProvokingIndexStride() : mesh.GetIndexStride();

			uint32_t indexOffset = 0;
			if (gg_topoAlloc.IsValid()) // GGMAX 3.159 (BR-0009 m1): the allocation that holds the index views
			{
				// In case the mesh general buffer is suballocated, the indexOffset is calculated relative to the beginning of the aliased buffer block:
				indexOffset = uint32_t(((uint64_t)gg_topoAlloc.byte_offset + ibv.offset) / ib_stride) + subset.indexOffset;
			}
			else
			{
				// In case the mesh general buffer is not suballocated, it is a standalone buffer and index offset is relative to itself
				indexOffset = uint32_t(ibv.offset / ib_stride) + subset.indexOffset;
			}

			// GGMAX 3.180: a tiled terrain mesh - one instance per camera, each drawn as the index ranges of the tiles its frustum touches
			static thread_local wi::vector<XMUINT3> gg_ranges; // instance, first index, index count
			gg_ranges.clear();
			uint32_t gg_drawn_indices = 0;
			const bool gg_tiled = instancedBatch.gg_cam_count > 0 && instancedBatch.gg_cam_count == instancedBatch.instanceCount
				&& !meshShaderPSO && !(pso_backside != nullptr && pso_backside->IsValid());
			if (gg_tiled)
			{
				const XMMATRIX gg_world = XMLoadFloat4x4(&vis.scene->matrix_objects[instancedBatch.gg_object]);
				static thread_local wi::vector<AABB> gg_boxes;
				gg_boxes.clear();
				for (const auto& tile : mesh.gg_tiles) gg_boxes.push_back(tile.box.transform(gg_world));
				for (uint32_t k = 0; k < instancedBatch.gg_cam_count; ++k)
				{
					const Frustum& f = gg_frusta[instancedBatch.gg_cams[k]];
					for (size_t t = 0; t < gg_boxes.size(); ++t)
					{
						const auto& tile = mesh.gg_tiles[t];
						if (tile.indexCount == 0 || !f.CheckBoxFast(gg_boxes[t])) continue;
						gg_drawn_indices += tile.indexCount;
						if (!gg_ranges.empty() && gg_ranges.back().x == k && gg_ranges.back().y + gg_ranges.back().z == tile.indexOffset)
							gg_ranges.back().z += tile.indexCount;
						else
							gg_ranges.push_back(XMUINT3(k, tile.indexOffset, tile.indexCount));
					}
				}
				gg_dbg_tile_tris[0].fetch_add(uint64_t(subset.indexCount / 3u) * instancedBatch.instanceCount, std::memory_order_relaxed);
				gg_dbg_tile_tris[1].fetch_add(gg_drawn_indices / 3u, std::memory_order_relaxed);
			}

			// GGMAX 1.67: HUD poly counter — main camera color pass only, counted once per
			// subset (a doublesided-transparent backside re-draw is not counted twice).
			// GGMAX BR-0056: not the second-chance draws - the CPU cannot know which ones the GPU skips (most of them), and
			// counting them would make POLYS read like occlusion culling had stopped. A rescued object counts from the
			// frame its late result marks it visible.
			if (renderPass == RENDERPASS_MAIN && (flags & DRAWSCENE_MAINCAMERA) && !(flags & DRAWSCENE_GG_SECOND_CHANCE))
			{
				gg_polycount_accum.fetch_add(gg_tiled ? uint64_t(gg_drawn_indices / 3u) : uint64_t(subset.indexCount / 3u) * instancedBatch.instanceCount, std::memory_order_relaxed);
			}
			// GGMAX 3.159 (BR-0009 FPS hunt): terrain chunk triangles per render pass (main camera / other) - POLYS sees
			// only the main colour pass, but the prepass, reflections and shadows draw chunks too. Running totals.
			if (instancedBatch.gg_terrain && renderPass < RENDERPASS_COUNT && !(flags & DRAWSCENE_GG_SECOND_CHANCE)) // BR-0056: as POLYS
			{
				gg_dbg_terrain_tris[renderPass][(flags & DRAWSCENE_MAINCAMERA) ? 0 : 1].fetch_add(gg_tiled ? uint64_t(gg_drawn_indices / 3u) : uint64_t(subset.indexCount / 3u) * instancedBatch.instanceCount * ((pso_backside != nullptr && pso_backside->IsValid()) ? 2u : 1u), std::memory_order_relaxed);
			}

			auto gg_draw_backside = [&]()
			{
				if (pso_backside == nullptr || !pso_backside->IsValid())
					return;
				device->BindPipelineState(pso_backside, cmd);
				device->PushConstants(&push, sizeof(push), cmd);
				if (meshShaderPSO)
				{
					device->DispatchMesh((mesh.cluster_ranges[subsetIndex].clusterCount + 31) / 32, instancedBatch.instanceCount, 1, cmd);
				}
				else
				{
					device->DrawIndexedInstanced(subset.indexCount, instancedBatch.instanceCount, indexOffset, 0, 0, cmd);
				}
			};
			if (!gg_backside_last)
				gg_draw_backside();

			device->BindPipelineState(pso, cmd);
			device->PushConstants(&push, sizeof(push), cmd);
			if (meshShaderPSO)
			{
				device->DispatchMesh((mesh.cluster_ranges[subsetIndex].clusterCount + 31) / 32, instancedBatch.instanceCount, 1, cmd);
			}
			else if (gg_tiled) // GGMAX 3.180
			{
				uint32_t gg_bound = 0; // push already points at instance 0
				for (const XMUINT3& r : gg_ranges)
				{
					if (r.x != gg_bound)
					{
						gg_bound = r.x;
						push.instance_offset = (uint)(instancedBatch.dataOffset + r.x * sizeof(ShaderMeshInstancePointer));
						device->PushConstants(&push, sizeof(push), cmd);
					}
					device->DrawIndexedInstanced(r.z, 1, indexOffset + r.y, 0, 0, cmd); // the tile offsets start at the (only) subset's first index
				}
			}
			else
			{
				device->DrawIndexedInstanced(subset.indexCount, instancedBatch.instanceCount, indexOffset, 0, 0, cmd);
			}
			if (gg_backside_last) // GGMAX 3.185
				gg_draw_backside();

		}
	};

	// The following loop is writing the instancing batches to a GPUBuffer:
	//	RenderQueue is sorted based on mesh index, so when a new mesh or stencil request is encountered, we need to flush the batch
	uint32_t instanceCount = 0;
	const bool gg_predicate_each = (flags & DRAWSCENE_GG_SECOND_CHANCE) != 0; // GGMAX BR-0056 (DrawScene checked it may run)
	for (const RenderBatch& batch : renderQueue.batches) // Do not break out of this loop!
	{
		const uint32_t meshIndex = batch.GetMeshIndex();
		const uint32_t instanceIndex = batch.GetInstanceIndex();
		const ObjectComponent& instance = vis.scene->objects[instanceIndex];
		const AABB& instanceAABB = vis.scene->aabb_objects[instanceIndex];
		const uint8_t userStencilRefOverride = instance.userStencilRef;
		const uint8_t lod = batch.lod_override == 0xFF ? (uint8_t)instance.lod : batch.lod_override;

		// GGMAX BR-0063 round 2 (Lee: "characters only"): GG character objects only, not every skinned mesh (rigged doors and
		// machinery keep the 12-09 contact-leak fixes); always false outside a spot / rect opaque shadow pass.
		const bool gg_character_here = gg_local_opaque_shadow_pass && gg_character_shadow_dx11_bias && instance.IsGGCharacter();

		// When we encounter a new mesh inside the global instance array, we begin a new RenderBatch:
		if (meshIndex != instancedBatch.meshIndex ||
			userStencilRefOverride != instancedBatch.userStencilRefOverride ||
			lod != instancedBatch.lod ||
			gg_character_here != instancedBatch.gg_character // GGMAX BR-0063: a character never shares a batch with a non-character
			)
		{
			batch_flush();

			instancedBatch = {};
			instancedBatch.meshIndex = meshIndex;
			instancedBatch.instanceCount = 0;
			instancedBatch.dataOffset = (uint32_t)(instances.offset + instanceCount * sizeof(ShaderMeshInstancePointer));
			instancedBatch.userStencilRefOverride = userStencilRefOverride;
			instancedBatch.forceAlphatestForDithering = 0;
			instancedBatch.aabb = AABB();
			instancedBatch.lod = lod;
			instancedBatch.gg_terrain = (instance.GetFilterMask() & FILTER_TERRAIN) != 0; // GGMAX 3.159
			if (instancedBatch.gg_terrain && gg_frusta != nullptr && gg_terrain_tile_cull && !vis.scene->meshes[meshIndex].gg_tiles.empty()
				&& vis.scene->meshes[meshIndex].subsets.size() == 1 && instanceIndex < vis.scene->matrix_objects.size())
			{
				instancedBatch.gg_object = instanceIndex; // GGMAX 3.180
			}
			instancedBatch.gg_character = gg_character_here; // GGMAX BR-0063
			instancedBatch.gg_distance = gg_wpe_interleave_here ? wi::math::Distance(vis.camera->Eye, instance.center) : 0.0f; // GGMAX BR-0028 (DrawScene's key, unrounded)
		}

		const float dither = gg_no_fade ? instance.GetTransparency() : std::max(instance.GetTransparency(), std::max(0.0f, batch.GetDistance() - instance.fadeDistance) / instance.radius);
		if (dither > 0.99f)
		{
			continue;
		}
		else if (dither > 0)
		{
			instancedBatch.forceAlphatestForDithering = 1;
		}
		if (instance.alphaRef < 1)
		{
			instancedBatch.forceAlphatestForDithering = 1;
		}

		if (forwardLightmaskRequest)
		{
			instancedBatch.aabb = AABB::Merge(instancedBatch.aabb, instanceAABB);
		}

		for (uint32_t camera_index = 0; camera_index < camera_count; ++camera_index)
		{
			const uint16_t camera_mask = 1 << camera_index;
			if ((batch.camera_mask & camera_mask) == 0)
				continue;

			ShaderMeshInstancePointer poi;
			poi.Create(instanceIndex, camera_index, dither);
			if (dither == 0 && meshIndex != instance.mesh_index) poi.SetNoWetmap(); // GGMAX 3.179

			// Write into actual GPU-buffer:
			std::memcpy((ShaderMeshInstancePointer*)instances.data + instanceCount, &poi, sizeof(poi)); // memcpy whole structure into mapped pointer to avoid read from uncached memory

			if (instancedBatch.gg_object == instanceIndex && instancedBatch.gg_cam_count < arraysize(instancedBatch.gg_cams)) // GGMAX 3.180
				instancedBatch.gg_cams[instancedBatch.gg_cam_count++] = (uint8_t)camera_index;
			instancedBatch.instanceCount++; // next instance in current InstancedBatch
			instanceCount++;
		}

		if (gg_predicate_each)
		{
			// GGMAX BR-0056: second chance - one draw per object, skipped by the GPU when this frame's occlusion query
			// for it found no visible pixel (the queue holds only objects with a query this frame - DrawScene).
			if (instancedBatch.instanceCount > 0)
			{
				const int gg_q = vis.scene->occlusion_results_objects[instanceIndex].occlusionQueries[vis.scene->queryheap_idx];
				if (gg_q >= 0)
				{
					device->PredicationBegin(&vis.scene->queryPredicationBuffer, (uint64_t)gg_q * sizeof(uint64_t),
						wi::scene::gg_occlusion_sc_invert_test ? PredicationOp::NOT_EQUAL_ZERO : PredicationOp::EQUAL_ZERO, cmd); // invert = harness control only
					batch_flush();
					device->PredicationEnd(cmd);
				}
			}
			instancedBatch = {}; // meshIndex ~0u: the next object starts its own batch
		}

	}

	batch_flush();

	device->EventEnd(cmd);
}

void RenderImpostors(
	const Visibility& vis,
	RENDERPASS renderPass,
	CommandList cmd
)
{
	const PipelineState* pso = &PSO_impostor[renderPass];
	if (IsWireRender())
	{
		if (renderPass != RENDERPASS_PREPASS && renderPass != RENDERPASS_PREPASS_DEPTHONLY)
		{
			pso = &PSO_impostor_wire;
		}
		else
		{
			return;
		}
	}

	if (vis.scene->impostors.GetCount() > 0 && pso != nullptr && vis.scene->impostorBuffer.IsValid())
	{
		device->EventBegin("RenderImpostors", cmd);

		device->BindStencilRef(STENCILREF_DEFAULT, cmd);
		device->BindPipelineState(pso, cmd);

		device->BindIndexBuffer(
			&vis.scene->impostorBuffer,
			vis.scene->impostor_ib_format == Format::R32_UINT ? IndexBufferFormat::UINT32 : IndexBufferFormat::UINT16,
			vis.scene->impostor_ib_format == Format::R32_UINT ? vis.scene->impostor_ib32.offset : vis.scene->impostor_ib16.offset,
			cmd
		);
		device->BindResource(&vis.scene->impostorBuffer, 0, cmd, vis.scene->impostor_vb_pos.subresource_srv);
		device->BindResource(&vis.scene->impostorBuffer, 2, cmd, vis.scene->impostor_data.subresource_srv);
		device->BindResource(&vis.scene->impostorArray, 1, cmd);

		device->DrawIndexedInstancedIndirect(&vis.scene->impostorBuffer, vis.scene->impostor_indirect.offset, cmd);

		device->EventEnd(cmd);
	}
}

void ProcessDeferredTextureRequests(CommandList cmd)
{
	if(!painttextures.empty())
	{
		device->EventBegin("Paint Into Texture", cmd);

		// batch begin barriers:
		for (auto& params : painttextures)
		{
			PushBarrier(GPUBarrier::Image(&params.editTex, params.editTex.desc.layout, ResourceState::UNORDERED_ACCESS));
		}
		FlushBarriers(cmd);

		// render splats:
		device->BindComputeShader(&shaders[CSTYPE_PAINT_TEXTURE], cmd);
		for (auto& params : painttextures)
		{
			// overwrites some params!
			if (params.brushTex.IsValid())
			{
				params.push.texture_brush = device->GetDescriptorIndex(&params.brushTex, SubresourceType::SRV);
			}
			else
			{
				params.push.texture_brush = -1;
			}
			if (params.revealTex.IsValid())
			{
				params.push.texture_reveal = device->GetDescriptorIndex(&params.revealTex, SubresourceType::SRV);
			}
			else
			{
				params.push.texture_reveal = -1;
			}
			params.push.texture_output = device->GetDescriptorIndex(&params.editTex, SubresourceType::UAV);
			assert(params.push.texture_output >= 0);

			if (params.push.texture_output < 0)
				continue;

			device->PushConstants(&params.push, sizeof(params.push), cmd);

			const uint diameter = params.push.xPaintBrushRadius * 2;
			const uint dispatch_dim = (diameter + PAINT_TEXTURE_BLOCKSIZE - 1) / PAINT_TEXTURE_BLOCKSIZE;
			device->Dispatch(dispatch_dim, dispatch_dim, 1, cmd);

			device->Barrier(GPUBarrier::Memory(&params.editTex), cmd);
		}

		// ending barriers:
		for (auto& params : painttextures)
		{
			PushBarrier(GPUBarrier::Image(&params.editTex, ResourceState::UNORDERED_ACCESS, params.editTex.desc.layout));
		}
		FlushBarriers(cmd);

		// mipgen tasks after paint:
		for (auto& params : painttextures)
		{
			if (params.editTex.desc.mip_levels > 1)
			{
				GenerateMipChain(params.editTex, MIPGENFILTER::MIPGENFILTER_LINEAR, cmd);
			}
		}

		// clear all paint tasks for this frame:
		painttextures.clear();

		device->EventEnd(cmd);
	}


	deferredMIPGenLock.lock();
	for (auto& it : deferredMIPGens)
	{
		MIPGEN_OPTIONS mipopt;
		mipopt.preserve_coverage = it.second;
		GenerateMipChain(it.first, MIPGENFILTER_LINEAR, cmd, mipopt);
	}
	deferredMIPGens.clear();
	for (auto& it : deferredBCQueue)
	{
		BlockCompress(it.first, it.second, cmd);
	}
	deferredBCQueue.clear();
	deferredMIPGenLock.unlock();
}

void UpdateVisibility(Visibility& vis)
{
	// Perform parallel frustum culling and obtain closest reflector:
	wi::jobsystem::context ctx;
	auto range = wi::profiler::BeginRangeCPU("Frustum Culling");

	assert(vis.scene != nullptr); // User must provide a scene!
	assert(vis.camera != nullptr); // User must provide a camera!

	// The parallel frustum culling is first performed in shared memory,
	//	then each group writes out it's local list to global memory
	//	The shared memory approach reduces atomics and helps the list to remain
	//	more coherent (less randomly organized compared to original order)
	static constexpr uint32_t groupSize = 63;
	static_assert(groupSize <= 256); // groupIndex must fit into uint8_t stream compaction element
	struct StreamCompaction
	{
		uint8_t list[groupSize];
		uint8_t count;
	};
	static constexpr size_t sharedmemory_size = sizeof(StreamCompaction);

	// Initialize visible indices:
	vis.Clear();

	if (!GetFreezeCullingCameraEnabled())
	{
		vis.frustum = vis.camera->frustum;
	}

	if (!GetOcclusionCullingEnabled() || GetFreezeCullingCameraEnabled())
	{
		vis.flags &= ~Visibility::ALLOW_OCCLUSION_CULLING;
	}

	if (vis.flags & Visibility::ALLOW_LIGHTS)
	{
		// Cull lights:
		const uint32_t light_loop = (uint32_t)std::min(vis.scene->aabb_lights.size(), vis.scene->lights.GetCount());
		vis.visibleLights.resize(light_loop);
		vis.visibleLightShadowRects.clear();
		vis.visibleLightShadowRects.resize(light_loop);
		wi::jobsystem::Dispatch(ctx, light_loop, groupSize, [&](wi::jobsystem::JobArgs args) {

			// Setup stream compaction:
			StreamCompaction& stream_compaction = *(StreamCompaction*)args.sharedmemory;
			if (args.isFirstJobInGroup)
			{
				stream_compaction.count = 0; // first thread initializes local counter
			}

			const AABB& aabb = vis.scene->aabb_lights[args.jobIndex];

			if ((aabb.layerMask & vis.layerMask) && vis.frustum.CheckBoxFast(aabb))
			{
				const LightComponent& light = vis.scene->lights[args.jobIndex];
				if (!light.IsInactive())
				{
					// Local stream compaction:
					stream_compaction.list[stream_compaction.count++] = args.groupIndex;
					if (light.IsVolumetricsEnabled())
					{
						vis.volumetriclight_request.store(true);
					}

					if (vis.flags & Visibility::ALLOW_OCCLUSION_CULLING)
					{
						if (!light.IsStatic() && light.GetType() != LightComponent::DIRECTIONAL && light.occlusionquery < 0)
						{
							if (!aabb.intersects(vis.camera->Eye))
							{
								light.occlusionquery = vis.scene->queryAllocator.fetch_add(1); // allocate new occlusion query from heap
							}
						}
					}
				}
			}

			// Global stream compaction:
			if (args.isLastJobInGroup && stream_compaction.count > 0)
			{
				uint32_t prev_count = vis.light_counter.fetch_add(stream_compaction.count);
				uint32_t groupOffset = args.groupID * groupSize;
				for (uint32_t i = 0; i < stream_compaction.count; ++i)
				{
					vis.visibleLights[prev_count + i] = groupOffset + stream_compaction.list[i];
				}
			}

			}, sharedmemory_size);
	}

	if (vis.flags & Visibility::ALLOW_OBJECTS)
	{
		// Cull objects:
		const uint32_t object_loop = (uint32_t)std::min(vis.scene->aabb_objects.size(), vis.scene->objects.GetCount());
		vis.visibleObjects.resize(object_loop);

		// GGMAX delta 1.30: apparent-size cull. Precompute the squared tangent threshold + camera eye once
		// (the per-object test then needs no sqrt). tangent = radius/distance cutoff; 0 = disabled. Only the
		// main view is culled this way (reflection/shadow passes clear ALLOW_OBJECTS or use their own path,
		// but the gate below is harmless for any view since it never removes near/large objects).
		const float apparentCullTangent = (float)gg_apparent_cull_bits.load(std::memory_order_relaxed) * 1e-6f;
		const float apparentCullTangentSq = apparentCullTangent * apparentCullTangent;
		const XMFLOAT3 apparentCullEye = vis.camera->Eye;

		// GGMAX 3.179: planar reflection cull (see gg_reflection_cull_below)
		const bool gg_refl = vis.gg_planar_reflection;
		const XMFLOAT4 gg_refl_plane = vis.camera->clipPlane;
		const bool gg_refl_below = gg_refl && gg_reflection_cull_below && (gg_refl_plane.x != 0 || gg_refl_plane.y != 0 || gg_refl_plane.z != 0);
		const float gg_refl_tan = gg_refl && gg_reflection_min_pixels > 0 && vis.camera->height > 0
			? gg_reflection_min_pixels * std::tan(vis.camera->fov * 0.5f) / vis.camera->height : 0.0f; // radius / distance of that many pixels across
		if (gg_refl)
		{
			gg_dbg_refl_below.store(0); gg_dbg_refl_small.store(0); gg_dbg_refl_kept.store(0);
		}

		// GGMAX 1.35: frame stamp for the visibility-pause consumers (animation system).
		const uint32_t gg_vis_frame_stamp = (uint32_t)GetDevice()->GetFrameCount();

		wi::jobsystem::Dispatch(ctx, object_loop, groupSize, [&](wi::jobsystem::JobArgs args) {

			// Setup stream compaction:
			StreamCompaction& stream_compaction = *(StreamCompaction*)args.sharedmemory;
			if (args.isFirstJobInGroup)
			{
				stream_compaction.count = 0; // first thread initializes local counter
			}

			const AABB& aabb = vis.scene->aabb_objects[args.jobIndex];

			bool visible = (aabb.layerMask & vis.layerMask) && vis.frustum.CheckBoxFast(aabb);

			// GGMAX 3.179: planar reflection - wholly below the mirror plane, or too small in the reflection target
			if (visible && gg_refl)
			{
				const XMFLOAT3 c = aabb.getCenter();
				const XMFLOAT3 h = aabb.getHalfWidth();
				// the box corner furthest to the kept side; 20 units of slack for vertices a shader moves (sway)
				if (gg_refl_below && gg_refl_plane.x * c.x + gg_refl_plane.y * c.y + gg_refl_plane.z * c.z + gg_refl_plane.w
					+ std::abs(gg_refl_plane.x) * h.x + std::abs(gg_refl_plane.y) * h.y + std::abs(gg_refl_plane.z) * h.z < -20.0f)
				{
					visible = false;
					gg_dbg_refl_below.fetch_add(1, std::memory_order_relaxed);
				}
				else if (gg_refl_tan > 0)
				{
					const float distSq = wi::math::DistanceSquared(apparentCullEye, c);
					const float radiusSq = h.x * h.x + h.y * h.y + h.z * h.z;
					if (distSq > radiusSq && radiusSq < gg_refl_tan * gg_refl_tan * distSq)
					{
						visible = false;
						gg_dbg_refl_small.fetch_add(1, std::memory_order_relaxed);
					}
				}
				if (visible) gg_dbg_refl_kept.fetch_add(1, std::memory_order_relaxed);
			}

			// GGMAX delta 1.30: apparent-size cull — drop objects that would render as a distant speck.
			// Cull when (radius/distance) < threshold, i.e. radius^2 < threshold^2 * distance^2. The
			// distSq > radiusSq guard keeps objects the camera is inside/next-to always visible.
			if (visible && apparentCullTangentSq > 0.0f)
			{
				const float distSq = wi::math::DistanceSquared(apparentCullEye, aabb.getCenter());
				const float radius = aabb.getRadius();
				const float radiusSq = radius * radius;
				if (distSq > radiusSq && radiusSq < apparentCullTangentSq * distSq)
				{
					visible = false;
				}
			}

			if (visible)
			{
				// Local stream compaction:
				stream_compaction.list[stream_compaction.count++] = args.groupIndex;

				ObjectComponent& object = vis.scene->objects[args.jobIndex]; // GGMAX 1.35: non-const for the visibility stamp
				object.gg_last_visible_frame = gg_vis_frame_stamp; // GGMAX 1.35
				Scene::OcclusionResult& occlusion_result = vis.scene->occlusion_results_objects[args.jobIndex];
				bool occluded = false;
				// GGMAX BR-0056: No-Occlusion Radius - a box within this distance of the camera is never occlusion
				// culled and takes no query (the opt-out path below), so a near occluder's edge cannot hide it.
				bool gg_near_keep = false;
				if ((vis.flags & Visibility::ALLOW_OCCLUSION_CULLING) && wi::scene::gg_occlusion_near_radius > 0)
				{
					const XMFLOAT3& e = vis.camera->Eye;
					const float ex = std::max({ aabb._min.x - e.x, e.x - aabb._max.x, 0.0f });
					const float ey = std::max({ aabb._min.y - e.y, e.y - aabb._max.y, 0.0f });
					const float ez = std::max({ aabb._min.z - e.z, e.z - aabb._max.z, 0.0f });
					const float r = wi::scene::gg_occlusion_near_radius;
					if (ex * ex + ey * ey + ez * ez < r * r)
					{
						gg_near_keep = true;
						occlusion_result.occlusionHistory |= 1; // visible this frame (IsOccluded below and in DrawScene)
						if (wi::scene::gg_occlusion_instrument)
						{
							wi::scene::gg_occlusion_near_kept.fetch_add(1, std::memory_order_relaxed);
						}
					}
				}
				if (wi::scene::gg_occlusion_force_all && (vis.flags & Visibility::ALLOW_OCCLUSION_CULLING) && !gg_near_keep
					&& !object.IsOcclusionQueryDisabled() && object.IsRenderable() && !aabb.intersects(vis.camera->Eye))
				{
					// GGMAX BR-0056 harness positive control only: every object that takes an occlusion query reads occluded
					occlusion_result.occlusionHistory = 0;
				}
				if (vis.flags & Visibility::ALLOW_OCCLUSION_CULLING)
				{
					occluded = occlusion_result.IsOccluded();
					if (occluded && wi::scene::gg_occlusion_instrument)
					{
						wi::scene::gg_occlusion_culls.fetch_add(1, std::memory_order_relaxed); // GGMAX BR-0046 instrument (harness only)
					}
				}

				if ((vis.flags & Visibility::ALLOW_REQUEST_REFLECTION) && object.IsRequestPlanarReflection() && !occluded)
				{
					// Planar reflection priority request:
					float dist = wi::math::DistanceEstimated(vis.camera->Eye, object.center);
					// GGMAX 3.179: this object's screen bounds, for the reflection crop
					XMFLOAT4 gg_box = XMFLOAT4(1, 1, -1, -1);
					bool gg_unbounded = false;
					if (object.mesh_index < vis.scene->meshes.GetCount())
					{
						for (const auto& gg_subset : vis.scene->meshes[object.mesh_index].subsets)
						{
							const MaterialComponent* gg_mat = vis.scene->materials.GetComponent(gg_subset.materialID);
							if (gg_mat != nullptr && gg_mat->shaderType == MaterialComponent::SHADERTYPE_WATER) gg_unbounded = true;
						}
					}
					const XMMATRIX gg_vp = vis.camera->GetViewProjection();
					for (int c = 0; c < 8 && !gg_unbounded; ++c)
					{
						const XMFLOAT3 gg_corner = aabb.corner(c);
						XMFLOAT4 q;
						XMStoreFloat4(&q, XMVector4Transform(XMVectorSet(gg_corner.x, gg_corner.y, gg_corner.z, 1), gg_vp));
						if (q.w < 0.1f) { gg_unbounded = true; break; }
						gg_box.x = std::min(gg_box.x, q.x / q.w); gg_box.y = std::min(gg_box.y, q.y / q.w);
						gg_box.z = std::max(gg_box.z, q.x / q.w); gg_box.w = std::max(gg_box.w, q.y / q.w);
					}
					vis.locker.lock();
					vis.gg_reflect_unbounded |= gg_unbounded;
					vis.gg_reflect_objects.x = std::min(vis.gg_reflect_objects.x, gg_box.x); vis.gg_reflect_objects.y = std::min(vis.gg_reflect_objects.y, gg_box.y);
					vis.gg_reflect_objects.z = std::max(vis.gg_reflect_objects.z, gg_box.z); vis.gg_reflect_objects.w = std::max(vis.gg_reflect_objects.w, gg_box.w);
					if (dist < vis.closestRefPlane)
					{
						vis.closestRefPlane = dist;
						XMVECTOR P = XMLoadFloat3(&object.center);
						XMVECTOR N = XMVectorSet(0, 1, 0, 0);
						N = XMVector3TransformNormal(N, XMLoadFloat4x4(&vis.scene->matrix_objects[args.jobIndex]));
						N = XMVector3Normalize(N);
						XMVECTOR _refPlane = XMPlaneFromPointNormal(P, N);
						XMStoreFloat4(&vis.reflectionPlane, _refPlane);

						vis.planar_reflection_visible = true;
					}
					vis.locker.unlock();
				}

				if (object.GetFilterMask() & FILTER_TRANSPARENT)
				{
					vis.transparents_visible.store(true);
				}

				if (object.mesh_blend_required)
				{
					vis.mesh_blend_visible.store(true);
				}

				if (vis.flags & Visibility::ALLOW_OCCLUSION_CULLING)
				{
					if (object.IsOcclusionQueryDisabled() || gg_near_keep) // GGMAX BR-0056: near radius = opted out this frame
					{
						// GGMAX: object opted out of occlusion queries — keep it visible every
						// frame (history shifts left each frame; without this it would decay
						// to permanently occluded). No query slot is ever allocated for it.
						occlusion_result.occlusionHistory |= 1;
					}
					else if (object.IsRenderable() && occlusion_result.occlusionQueries[vis.scene->queryheap_idx] < 0)
					{
						if (aabb.intersects(vis.camera->Eye))
						{
							// camera is inside the instance, mark it as visible in this frame:
							occlusion_result.occlusionHistory |= 1;
						}
						else if (!occluded && occlusion_result.gg_seen >= 2 && wi::scene::gg_occlusion_query_interval > 1
							&& (args.jobIndex + device->GetFrameCount()) % wi::scene::gg_occlusion_query_interval != 0)
						{
							occlusion_result.gg_query_skipped[vis.scene->queryheap_idx] = true; // GGMAX 3.185: not its turn, stays visible
						}
						else
						{
							occlusion_result.occlusionQueries[vis.scene->queryheap_idx] = vis.scene->queryAllocator.fetch_add(1); // allocate new occlusion query from heap
							occlusion_result.gg_culled_at_query[vis.scene->queryheap_idx] = occluded; // GGMAX BR-0046 instrument
						}
					}
				}
			}

			// Global stream compaction:
			if (args.isLastJobInGroup && stream_compaction.count > 0)
			{
				uint32_t prev_count = vis.object_counter.fetch_add(stream_compaction.count);
				uint32_t groupOffset = args.groupID * groupSize;
				for (uint32_t i = 0; i < stream_compaction.count; ++i)
				{
					vis.visibleObjects[prev_count + i] = groupOffset + stream_compaction.list[i];
				}
			}

			}, sharedmemory_size);
	}

	if (vis.flags & Visibility::ALLOW_DECALS)
	{
		// Note: decals must be appended in order for correct blending, must not use parallelization!
		wi::jobsystem::Execute(ctx, [&](wi::jobsystem::JobArgs args) {
			for (size_t i = 0; i < vis.scene->aabb_decals.size(); ++i)
			{
				const AABB& aabb = vis.scene->aabb_decals[i];

				if ((aabb.layerMask & vis.layerMask) && vis.frustum.CheckBoxFast(aabb))
				{
					vis.visibleDecals.push_back(uint32_t(i));
				}
			}
		});
	}

	if (vis.flags & Visibility::ALLOW_ENVPROBES)
	{
		// Note: probes must be appended in order for correct blending, must not use parallelization!
		wi::jobsystem::Execute(ctx, [&](wi::jobsystem::JobArgs args) {
			for (size_t i = 0; i < vis.scene->aabb_probes.size(); ++i)
			{
				const AABB& aabb = vis.scene->aabb_probes[i];

				if ((aabb.layerMask & vis.layerMask) && vis.frustum.CheckBoxFast(aabb))
				{
					vis.visibleEnvProbes.push_back((uint32_t)i);
				}
			}
			});
	}

	if (vis.flags & Visibility::ALLOW_EMITTERS)
	{
		wi::jobsystem::Execute(ctx, [&](wi::jobsystem::JobArgs args) {
			// Cull emitters:
			for (size_t i = 0; i < vis.scene->emitters.GetCount(); ++i)
			{
				const wi::EmittedParticleSystem& emitter = vis.scene->emitters[i];
				if (!(emitter.layerMask & vis.layerMask))
				{
					continue;
				}
				// GGMAX 2.00: restore the DX11 fork's per-emitter render gates. The port
				// dropped these two lines, which is why the game's "not visible" emitter
				// action (its most-called one) could not be honoured even once un-stubbed.
				if (!emitter.IsVisible())
				{
					continue;
				}
				if (!emitter.IsActive())
				{
					continue;
				}
				vis.visibleEmitters.push_back((uint32_t)i);
			}
			});
	}

	if (vis.flags & Visibility::ALLOW_HAIRS)
	{
		wi::jobsystem::Execute(ctx, [&](wi::jobsystem::JobArgs args) {
			// Cull hairs:
			for (size_t i = 0; i < vis.scene->hairs.GetCount(); ++i)
			{
				const wi::HairParticleSystem& hair = vis.scene->hairs[i];
				if (!(hair.layerMask & vis.layerMask))
				{
					continue;
				}
				if (!hair.regenerate_frame)
				{
					const float dist = wi::math::Distance(vis.camera->Eye, hair.aabb.getCenter());
					const float radius = hair.aabb.getRadius();
					if (dist - radius > hair.viewDistance)
						continue;
				}
				if (hair.meshID == INVALID_ENTITY || !vis.frustum.CheckBoxFast(hair.aabb))
				{
					continue;
				}
				vis.visibleHairs.push_back((uint32_t)i);
			}
			});
	}

	if (vis.flags & Visibility::ALLOW_COLLIDERS)
	{
		wi::jobsystem::Execute(ctx, [&](wi::jobsystem::JobArgs args) {
			for (size_t i = 0; i < vis.scene->collider_count_gpu; ++i)
			{
				ColliderComponent collider = vis.scene->colliders_gpu[i];
				if (!(collider.layerMask & vis.layerMask))
				{
					continue;
				}
				if (!vis.frustum.CheckBoxFast(vis.scene->aabb_colliders_gpu[i]))
				{
					continue;
				}
				collider.dist = wi::math::DistanceSquared(vis.scene->aabb_colliders_gpu[i].getCenter(), vis.camera->Eye);
				vis.visibleColliders.push_back(collider);
			}
			// Ragdoll GPU colliders:
			for (size_t i = 0; i < vis.scene->humanoids.GetCount(); ++i)
			{
				uint32_t layerMask = ~0u;

				Entity entity = vis.scene->humanoids.GetEntity(i);
				const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
				if (layer != nullptr)
				{
					layerMask = layer->layerMask;
				}

				const HumanoidComponent& humanoid = vis.scene->humanoids[i];
				const bool capsule_shadow = !humanoid.IsCapsuleShadowDisabled();
				for (auto& bodypart : humanoid.ragdoll_bodyparts)
				{
					Sphere sphere = bodypart.capsule.getSphere();
					sphere.radius *= CAPSULE_SHADOW_BOLDEN;
					sphere.radius += CAPSULE_SHADOW_AFFECTION_RANGE;
					if (!vis.camera->frustum.CheckSphere(sphere.center, sphere.radius))
						continue;

					ColliderComponent collider;
					collider.layerMask = layerMask;
					collider.shape = ColliderComponent::Shape::Capsule;
					collider.capsule = bodypart.capsule;
					collider.SetCapsuleShadowEnabled(capsule_shadow);
					collider.dist = wi::math::DistanceSquared(sphere.center, vis.camera->Eye);
					vis.visibleColliders.push_back(collider);
				}
			}
			// GPU colliders sorting to camera priority:
			std::sort(vis.visibleColliders.begin(), vis.visibleColliders.end(), [](const ColliderComponent& a, const ColliderComponent& b) {
				return a.dist < b.dist;
			});
		});
	}

	wi::jobsystem::Wait(ctx);

	// finalize stream compaction:
	vis.visibleObjects.resize((size_t)vis.object_counter.load());
	if (vis.gg_planar_reflection && gg_dbg_refl_capture) { gg_dbg_refl_capture = 0; gg_dbg_refl_list = vis.visibleObjects; } // GGMAX 3.179 harness
	vis.visibleLights.resize((size_t)vis.light_counter.load());

	// GGMAX BR-0006: nearest lights first, as the DX11 fork sorted them. The list is filled by parallel jobs and appended in
	// completion order, so it changed every frame, and every consumer that keeps only the first N - the frame's entity
	// array (SHADER_ENTITY_COUNT = 256; a tester's level had 348 visible lights), the 64 lights a forward batch can index -
	// dropped a DIFFERENT set each frame: nearby flame lights blinked off in about one frame in four. Directional lights
	// first (DX11 keyed them 0), then by distance from the camera, ties by index; a NaN position after every finite one.
	if (vis.visibleLights.size() > 1 && vis.camera != nullptr)
	{
		const XMFLOAT3 eye = vis.camera->Eye;
		const auto& lights = vis.scene->lights;
		auto key = [&](uint32_t i) {
			if (lights[i].GetType() == LightComponent::DIRECTIONAL)
				return -1.0f;
			const float d = wi::math::DistanceSquared(eye, lights[i].position);
			return d == d ? d : std::numeric_limits<float>::max();
		};
		std::sort(vis.visibleLights.begin(), vis.visibleLights.end(), [&](uint32_t a, uint32_t b) {
			const float ka = key(a), kb = key(b);
			return ka < kb || (ka == kb && a < b);
		});

		// Keep only the lights the entity array can take after the decals and env probes UpdatePerFrameData writes first:
		// it writes lights in TYPE groups (spot before point), so without this every visible spot light, however far,
		// displaced nearer point lights, where DX11 kept the nearest of any type - and the dropped lights still competed
		// for shadow-atlas space. One slot stays free: a full array lets the next group overwrite its last entry.
		const size_t taken = std::min((size_t)MAX_SHADER_DECAL_COUNT, vis.visibleDecals.size())
			+ std::min((size_t)MAX_SHADER_PROBE_COUNT, vis.visibleEnvProbes.size()) + 1;
		const size_t budget = taken < SHADER_ENTITY_COUNT ? SHADER_ENTITY_COUNT - taken : 0;
		if (vis.visibleLights.size() > budget)
		{
			vis.visibleLights.resize(budget);
		}
	}

	if (vis.scene->weather.IsOceanEnabled())
	{
		bool occluded = false;
		if (vis.flags & Visibility::ALLOW_OCCLUSION_CULLING)
		{
			vis.scene->ocean.occlusionQueries[vis.scene->queryheap_idx] = vis.scene->queryAllocator.fetch_add(1); // allocate new occlusion query from heap
			if (vis.scene->ocean.IsOccluded())
			{
				occluded = true;
			}
		}

		if ((vis.flags & Visibility::ALLOW_REQUEST_REFLECTION) && !occluded)
		{
			// Ocean will override any current reflectors
			vis.planar_reflection_visible = true;
			vis.gg_reflect_ocean = true; // GGMAX 3.179
			XMVECTOR _refPlane = XMPlaneFromPointNormal(XMVectorSet(0, vis.scene->weather.oceanParameters.waterHeight, 0, 0), XMVectorSet(0, 1, 0, 0));
			XMStoreFloat4(&vis.reflectionPlane, _refPlane);
		}
	}

	// Shadow atlas packing:
	if ((IsShadowsEnabled() && (vis.flags & Visibility::ALLOW_SHADOW_ATLAS_PACKING) && !vis.visibleLights.empty()) || vis.scene->weather.rain_amount > 0)
	{
		auto range = wi::profiler::BeginRangeCPU("Shadowmap packing");
		// ★★★ GGMAX 3.29: snap the distance-driven resolution to a few discrete steps.
		//
		// Stock sizes every local shadow rect from min(1, range/dist), a CONTINUOUS function of the
		// camera's distance to the light. The Phase 2 static cache keys on the rect (rw/rh are part
		// of LocalShadowSlot), so a single texel of change in any rect sets localAtlasFullClear and
		// re-renders EVERY local shadow that frame. Walking forward therefore costs a full shadow
		// re-render on every single frame, and stopping instantly returns to nearly zero - which is
		// precisely the 1.5 -> 3 -> 1.5 ms Lee measured, and 6 -> 25 ms on the old AMD card.
		//
		// ★ CEIL, not round: the quantised amount is always >= the continuous one, so no shadow is
		// ever LOWER resolution than stock would have made it. This buys stability without trading
		// quality - the cost is slightly larger rects on average, paid once per tier crossing rather
		// than every frame.
		auto gg_QuantiseShadowAmount = [](float amount) -> float
		{
			const int steps = gg_shadow_res_steps;
			if (steps <= 0) return amount;              // 0 = stock continuous behaviour
			if (amount <= 0.0f) return amount;
			float q = std::ceil(amount * (float)steps) / (float)steps;
			return (q > 1.0f) ? 1.0f : q;
		};
		float iterative_scaling = 1;
		vis.rain_blocker_shadow_rect = {}; // GGMAX BR-0034: re-set by the pack below only while it rains

		// --- GG Phase 1: cap local shadow casters. Built ONCE (not per iterative_scaling retry).
		// Denied lights get no atlas rect and have their CAST_SHADOW flag withheld (below), so they
		// render fully lit (DX11 iCulledPointShadows look). Budget < 0 => that type uncapped.
		// GGMAX 2.07: spot/rect and point casters compete in SEPARATE pools against their own knobs
		// (iShadowSpotMax / iShadowPointMax) — they used to share one pool sized from the point knob.
		const bool localBudgetActive = GG_LocalShadowBudgetActive();
		wi::vector<uint8_t> localGranted(vis.scene->lights.GetCount(), 1); // 1 = may receive a shadow rect
		localShadowGrantedCount = 0;
		localShadowCappedCount = 0;
		localShadowRenderedCount = 0;
		if (localBudgetActive)
		{
			struct ShadowCand { uint32_t idx; wi::ecs::Entity ent; float score; };
			wi::vector<ShadowCand> candsSpot;  // SPOT + RECTANGLE vs localShadowBudgetSpot
			wi::vector<ShadowCand> candsPoint; // POINT vs localShadowBudgetPoint
			candsSpot.reserve(vis.visibleLights.size());
			candsPoint.reserve(vis.visibleLights.size());
			for (uint32_t li : vis.visibleLights)
			{
				const LightComponent& L = vis.scene->lights[li];
				if (L.IsInactive() || !L.IsCastingShadow() || L.IsStatic())
					continue;
				const auto lt = L.GetType();
				if (lt != LightComponent::POINT && lt != LightComponent::SPOT && lt != LightComponent::RECTANGLE)
					continue; // never cap the directional sun
				const float d = std::max(0.001f, wi::math::Distance(vis.camera->Eye, L.position));
				ShadowCand c;
				c.idx = li;
				c.ent = vis.scene->lights.GetEntity(li);
				c.score = L.GetRange() / d; // priority: larger range / nearer = keep
				// Phase 1.5 hysteresis: an incumbent (granted last frame) keeps its slot unless a
				// challenger beats it by >15%. Bias its score up so the granted set is stable under
				// camera motion (no shadow-pop). Keyed on Entity, not the reused per-frame light index.
				for (size_t p = 0; p < localShadowGrantedPrev.size(); ++p)
					if (localShadowGrantedPrev[p] == c.ent) { c.score *= 1.15f; break; }
				if (lt == LightComponent::POINT) candsPoint.push_back(c); else candsSpot.push_back(c);
			}
			localShadowGrantedPrev.clear();
			auto applyBudget = [&](wi::vector<ShadowCand>& cands, int typeBudget)
			{
				if (typeBudget < 0)
				{
					// this type uncapped: all its candidates keep their default grant
					localShadowGrantedCount += (int)cands.size();
					for (size_t i = 0; i < cands.size(); ++i)
						localShadowGrantedPrev.push_back(cands[i].ent);
					return;
				}
				if ((int)cands.size() > typeBudget)
				{
					if (typeBudget > 0)
					{
						std::nth_element(cands.begin(), cands.begin() + typeBudget, cands.end(),
							[](const ShadowCand& a, const ShadowCand& b) {
								return a.score > b.score || (a.score == b.score && a.idx < b.idx);
							});
					}
					for (size_t i = (size_t)typeBudget; i < cands.size(); ++i)
						localGranted[cands[i].idx] = 0; // denied -> no rect -> rendered unshadowed
					localShadowCappedCount += (int)cands.size() - typeBudget;
				}
				const int grantN = std::min((int)cands.size(), typeBudget);
				localShadowGrantedCount += grantN;
				// Remember this frame's granted set for next-frame hysteresis.
				for (int i = 0; i < grantN; ++i)
					localShadowGrantedPrev.push_back(cands[i].ent);
			};
			applyBudget(candsSpot, localShadowBudgetSpot);
			applyBudget(candsPoint, localShadowBudgetPoint);
		}
		else
		{
			localShadowGrantedPrev.clear();
		}

		// GGMAX 3.68: the shadow packer's containing size was a SESSION HIGH-WATER MARK, and the
		// atlas faithfully allocated it. wi::rectpacker::State::clear() deliberately does NOT reset
		// width/height (its own comment says so), add_rect() only ever grows them, and pack() starts
		// from the current size and only ever DOUBLES - it never searches downward. vis.shadow_packer
		// lives inside RenderPath3D::visibility_main, i.e. for the whole process, and
		// Visibility::Clear() never touches it. So once ONE light-heavy level pushed the bound to
		// 16384x4096, every later level allocated a 260 MB atlas for rects that wanted 20 MB, and it
		// also made 3.66's shrink unreachable: the packer is structurally incapable of reporting a
		// size smaller than the atlas it already caused.
		// Reset it HERE, per pack attempt (the iterative_scaling retry must recompute from scratch too).
		// NOT in State::clear(): State has exactly two users and the other, wiFont.cpp's glyph atlas,
		// legitimately wants the ratchet.
		int gg_packerRetainedW = 0, gg_packerRetainedH = 0; // trace only: the bound we just discarded
		while (iterative_scaling > 0.03f)
		{
			vis.shadow_packer.clear();
			gg_packerRetainedW = std::max(gg_packerRetainedW, vis.shadow_packer.width);
			gg_packerRetainedH = std::max(gg_packerRetainedH, vis.shadow_packer.height);
			vis.shadow_packer.width = 0;
			vis.shadow_packer.height = 0;
			if (vis.scene->weather.rain_amount > 0)
			{
				// Rain blocker:
				wi::rectpacker::Rect rect = {};
				rect.id = -1;
				rect.w = rect.h = 128;
				vis.shadow_packer.add_rect(rect);
			}
			for (uint32_t lightIndex : vis.visibleLights)
			{
				const LightComponent& light = vis.scene->lights[lightIndex];
				if (light.IsInactive())
					continue;
				if (!light.IsCastingShadow() || light.IsStatic())
					continue;
				if (localBudgetActive && light.GetType() != LightComponent::DIRECTIONAL && localGranted[lightIndex] == 0)
					continue; // GG Phase 1: denied by the local-shadow budget -> no rect -> unshadowed

				const float dist = wi::math::Distance(vis.camera->Eye, light.position);
				const float range = light.GetRange();
				// GGMAX 3.29: quantised so the atlas layout is piecewise-constant under camera motion.
				// iterative_scaling stays outside the quantiser - it is the packer's global retry scale,
				// not a per-light distance term, and it is already constant across a given pack attempt.
				const float amount = gg_QuantiseShadowAmount(std::min(1.0f, range / std::max(0.001f, dist)))
					* iterative_scaling;

				wi::rectpacker::Rect rect = {};
				rect.id = int(lightIndex);
				switch (light.GetType())
				{
				case LightComponent::DIRECTIONAL:
				{
					const int cascade_count = int(light.cascade_distances.size() + vis.scene->character_dedicated_shadows.size());
					if (light.forced_shadow_resolution >= 0)
					{
						rect.w = light.forced_shadow_resolution * cascade_count;
						rect.h = light.forced_shadow_resolution;
					}
					else
					{
						rect.w = int(max_shadow_resolution_2D * iterative_scaling) * cascade_count;
						rect.h = int(max_shadow_resolution_2D * iterative_scaling);
					}
				}
				break;
				case LightComponent::SPOT:
				case LightComponent::RECTANGLE:
					if (light.forced_shadow_resolution >= 0)
					{
						rect.w = int(light.forced_shadow_resolution);
						rect.h = int(light.forced_shadow_resolution);
					}
					else if (gg_SpotUsesRimShadow(light))
					{
						// GGMAX 2026-12-09: a wide spot as a RIM strip (see gg_spot_rim_shadow_deg). N even (the 4 rim tiles are N/2),
						// strip = 3N x N. This is the only rim decision; the fill and the draw read the strip shape (gg_SpotRimRect).
						const int gg_face = std::max(2, int(max_shadow_resolution_spot * gg_spot_rim_face_scale * amount) & ~1);
						rect.w = gg_face * 3;
						rect.h = gg_face;
					}
					else
					{
						// GGMAX 2.07: spot/rect lights size from the spot resolution knob, not the sun cascade knob
						rect.w = int(max_shadow_resolution_spot * amount);
						rect.h = int(max_shadow_resolution_spot * amount);
					}
					break;
				case LightComponent::POINT:
					if (light.forced_shadow_resolution >= 0)
					{
						rect.w = int(light.forced_shadow_resolution) * 6;
						rect.h = int(light.forced_shadow_resolution);
					}
					else
					{
						// GGMAX BR-0044: never shrink a point cube face below min(setting, 128). The importance scaling took a
						// light across the room down to 32x32 faces at a 128 setting: the 3x3 filter and the 1.1% distance bias
						// then span more than a wall is thick and the light leaked through (DX11 always drew the full setting).
						int gg_face = int(max_shadow_resolution_cube * amount);
						if (gg_point_lowres_bias_enable)
							gg_face = std::max(gg_face, int(std::min(max_shadow_resolution_cube, 128) * iterative_scaling)); // the packer's retry scale still shrinks it when the atlas is full
						rect.w = gg_face * 6;
						rect.h = gg_face;
					}
					break;
				default:
					break;
				}
				if (rect.w > 8 && rect.h > 8)
				{
					vis.shadow_packer.add_rect(rect);
				}
			}
			if (!vis.shadow_packer.rects.empty())
			{
				// GGMAX BR-0006: pack in scene order, not visibleLights order (now distance-sorted). stb_rect_pack keeps the
				// input order of equal-size rects, so a camera-dependent order swapped two same-size casters' atlas places
				// whenever they swapped distance rank, and the static local-shadow cache (3.29) then re-rendered every local
				// shadow and the sun. Ids are unique (one rect per light; the rain blocker is -1, first).
				std::sort(vis.shadow_packer.rects.begin(), vis.shadow_packer.rects.end(),
					[](const wi::rectpacker::Rect& a, const wi::rectpacker::Rect& b) { return a.id < b.id; });

				// GGMAX 1.58b: atlas cap 8192 -> 16384 (D3D12 max texture dim). At 8192 the five
				// 2048 sun cascades (10240 wide) could never fit, so the packer's iterative_scaling
				// silently HALVED them to 1024/cascade — the DX11 build's Texture2DArray ran true
				// 2048. With 16384 the "2048" quality setting finally means 2048.
				if (vis.shadow_packer.pack(16384))
				{
					// GGMAX BR-0034: a lambda so a sticky re-placement (below) can hand its places out the same way.
					auto ggAssignPackedRects = [&]()
					{
					for (auto& rect : vis.shadow_packer.rects)
					{
						if (rect.id == -1)
						{
							// Rain blocker:
							if (rect.was_packed)
							{
								vis.rain_blocker_shadow_rect = rect;
							}
							else
							{
								vis.rain_blocker_shadow_rect = {};
							}
							continue;
						}
						uint32_t lightIndex = uint32_t(rect.id);
						wi::rectpacker::Rect& lightrect = vis.visibleLightShadowRects[lightIndex];
						const LightComponent& light = vis.scene->lights[lightIndex];
						if (rect.was_packed)
						{
							lightrect = rect;

							// Remove slice multipliers from rect:
							switch (light.GetType())
							{
							case LightComponent::DIRECTIONAL:
							{
								const int cascade_count = int(light.cascade_distances.size() + vis.scene->character_dedicated_shadows.size());
								lightrect.w /= cascade_count;
							}
							break;
							case LightComponent::POINT:
								lightrect.w /= 6;
								break;
							default:
								break;
							}
						}
					}
					};
					ggAssignPackedRects();

					// GGMAX 2.06: record the pack outcome for the harness (DUMP_SHADOWRECTS)
					gg_dbg_shadow_pack_scale = iterative_scaling;
					gg_dbg_shadow_rect_count = 0;
					for (auto& dbg_rect : vis.shadow_packer.rects)
					{
						if (dbg_rect.id == -1 || !dbg_rect.was_packed) continue;
						if (gg_dbg_shadow_rect_count >= 64) break;
						uint32_t dbg_li = uint32_t(dbg_rect.id);
						GGShadowRectDbg& d = gg_dbg_shadow_rects[gg_dbg_shadow_rect_count++];
						d.entity = (uint32_t)vis.scene->lights.GetEntity(dbg_li);
						// GGMAX 3.68: record the PACKED rect, not visibleLightShadowRects[] - the slice
						// multiplier has been divided out of that one by now, so DUMP_SHADOWRECTS was
						// printing the sun's per-cascade width and could never be reconciled against the
						// packer's containing width. Report the packed rect plus the slice count.
						d.w = dbg_rect.w;
						d.h = dbg_rect.h;
						d.type = (int)vis.scene->lights[dbg_li].GetType();
						d.slices = 1;
						if (d.type == (int)LightComponent::DIRECTIONAL)
							d.slices = int(vis.scene->lights[dbg_li].cascade_distances.size() + vis.scene->character_dedicated_shadows.size());
						else if (d.type == (int)LightComponent::POINT)
							d.slices = 6;
						else if (d.type == (int)LightComponent::SPOT && d.h > 0 && d.w == d.h * 3)
							d.slices = 3; // GGMAX 2026-12-09 RIM strip: per = the N x N centre map (+ four N/2 x N rim maps)
					}

					// GGMAX 3.66: this used to be grow-only, and nothing anywhere made the atlas smaller. One
					// light-heavy level therefore pinned its size for the rest of the process - 16384x4096 =
					// 260 MB across the hub demos, on levels whose own packer wants 20 MB.
					// A SHRINK IS THE SAME OPERATION AS A GROW - the identical CreateTexture on the identical
					// global, at the identical point in the frame - so it carries no risk the grow path does
					// not already carry every time a level gets heavier.
					// It is gated twice so it cannot thrash. (a) gg_shadowAtlasShrinkArmed is a ONE-SHOT set
					// at a level load and consumed by the first shrink, so nothing shrinks while simply flying
					// around a level; (b) the packer must want at most HALF the current atlas in a dimension,
					// so a marginal difference is ignored. If a shrink lands too small because it fired during
					// the load, the ordinary grow path corrects it on the next frame.
					// GGMAX 3.185: the height the rects really take, in steps of 512. The packer doubles its height until they fit, so the sun's
					// 2048 lines and one strip of 128 for the lamps made an atlas of 4096 lines (162 MB for 86 MB of maps in Aztec Game Kit).
					int gg_needHeight = 0;
					for (auto& rr : vis.shadow_packer.rects)
					{
						if (rr.was_packed) gg_needHeight = std::max(gg_needHeight, int(rr.y + rr.h));
					}
					gg_needHeight = std::min(vis.shadow_packer.height, (gg_needHeight + 511) & ~511);
					const bool gg_atlasGrow = (int)shadowMapAtlas.desc.width < vis.shadow_packer.width
						|| (int)shadowMapAtlas.desc.height < gg_needHeight;
					// GGMAX 3.69: qualifying is not enough - it has to keep qualifying. During a level load
					// only the sun is visible for a few frames, which qualifies trivially and would spend the
					// one-shot arm on a size the level is about to outgrow.
					const bool gg_shrinkWanted = !gg_atlasGrow && gg_shadowAtlasShrinkArmed
						&& ((int)shadowMapAtlas.desc.width >= vis.shadow_packer.width * 2
							|| (int)shadowMapAtlas.desc.height >= gg_needHeight * 2);
					if (gg_shrinkWanted) gg_shadowAtlasShrinkStreak++; else gg_shadowAtlasShrinkStreak = 0;
					const bool gg_atlasShrink = gg_shrinkWanted && gg_shadowAtlasShrinkStreak >= GG_SHADOW_SHRINK_SETTLE;
					// Report the first evaluation after arming and then every ~1500 frames, up to 8 times: the
					// number that matters is the packer size once the level has SETTLED, which is tens of
					// seconds after the arm, and a one-shot report only ever showed the arm-time value.
					const bool gg_reportNow = gg_shadowAtlasShrinkArmed && !gg_atlasGrow && !gg_atlasShrink
						&& gg_shadowAtlasShrinkReports < 8
						&& (gg_shadowAtlasShrinkReports == 0 || (device->GetFrameCount() % 1500) == 0);
					if (gg_reportNow)
					{
						gg_shadowAtlasShrinkReports++;
						char gg_msg[224];
						snprintf(gg_msg, sizeof(gg_msg),
							"GGATLAS noshrink: atlas %ux%u packer %dx%d (need packer*2 <= atlas) rects=%d streak=%d/%d frame=%llu",
							shadowMapAtlas.desc.width, shadowMapAtlas.desc.height,
							vis.shadow_packer.width, vis.shadow_packer.height,
							(int)vis.shadow_packer.rects.size(),
							gg_shadowAtlasShrinkStreak, GG_SHADOW_SHRINK_SETTLE,
							(unsigned long long)device->GetFrameCount());
						gg_atlas_trace(gg_msg);
					}
					if (gg_atlasGrow || gg_atlasShrink)
					{
						if (gg_atlasShrink) gg_shadowAtlasShrinkArmed = false;
						// NOTE on the shadow caches (localShadowCacheAtlasW/H below, and the sun's
						// delayedShadowState): both key on the atlas DIMENSIONS rather than on texture identity,
						// and that stays correct here BY CONSTRUCTION - a grow requires the atlas to be smaller
						// than the packer and a shrink requires it to be at least twice as large, so either way
						// the new dimensions differ from the old and both caches notice. (An earlier attempt at
						// this fix released the atlas outright, which made same-dimension recreation reachable and
						// would have needed both caches invalidated by hand.)
						// GGMAX 3.66 DIAG (temporary): name what drives the atlas size. Prints the outgoing size,
						// the packer size that forced the new one, how many shadow rects packed and how many lights
						// were visible - so a release immediately undone by the OUTGOING level's lights is
						// distinguishable from a level that genuinely needs a big atlas.
						{
							int gg_packed = 0;
							for (auto& rr : vis.shadow_packer.rects) if (rr.was_packed) gg_packed++;
							char gg_msg[320];
							snprintf(gg_msg, sizeof(gg_msg),
								"GGATLAS create: %ux%u -> %dx%d (3.68 discarded retained bound %dx%d) packedrects=%d/%d visiblelights=%d frame=%llu",
								shadowMapAtlas.desc.width, shadowMapAtlas.desc.height,
								vis.shadow_packer.width, vis.shadow_packer.height,
								gg_packerRetainedW, gg_packerRetainedH,
								gg_packed, (int)vis.shadow_packer.rects.size(),
								(int)vis.visibleLights.size(), (unsigned long long)device->GetFrameCount());
							gg_atlas_trace(gg_msg);
						}
						TextureDesc desc;
						desc.width = uint32_t(vis.shadow_packer.width);
						desc.height = std::max(uint32_t(gg_needHeight), shadowMapAtlas.IsValid() && gg_atlasGrow && (int)shadowMapAtlas.desc.width == vis.shadow_packer.width ? shadowMapAtlas.desc.height : 0u); // GGMAX 3.185
						desc.format = format_depthbuffer_shadowmap;
						desc.bind_flags = BindFlag::DEPTH_STENCIL | BindFlag::SHADER_RESOURCE;
						desc.layout = ResourceState::SHADER_RESOURCE;
						desc.misc_flags = ResourceMiscFlag::TEXTURE_COMPATIBLE_COMPRESSION;
						device->CreateTexture(&desc, nullptr, &shadowMapAtlas);
						device->SetName(&shadowMapAtlas, "shadowMapAtlas");

						// GGMAX 1.78: only pay for the transparent atlas if the feature is on.
						// It is the same dimensions as the depth atlas but RGBA16F, so it costs
						// twice the depth atlas — 160 MB on a typical level, 512 MB on the four
						// demos with large shadow packers.
						if (gg_transparent_shadows)
						{
							desc.format = format_rendertarget_shadowmap;
							desc.bind_flags = BindFlag::RENDER_TARGET | BindFlag::SHADER_RESOURCE;
							desc.layout = ResourceState::SHADER_RESOURCE;
							desc.clear.color[0] = 1;
							desc.clear.color[1] = 1;
							desc.clear.color[2] = 1;
							desc.clear.color[3] = 0;
							device->CreateTexture(&desc, nullptr, &shadowMapAtlas_Transparent);
							device->SetName(&shadowMapAtlas_Transparent, "shadowMapAtlas_Transparent");
						}

					}

					// GGMAX BR-0034: sticky places (see gg_StickyPlaceShadowRects). Only for the main visibility (the one
					// whose layout DrawShadowmaps renders and the local cache keys on) and only while the atlas keeps its
					// size - a new atlas is a full clear anyway and the old places may not fit it.
					if ((vis.flags & Visibility::ALLOW_SHADOW_ATLAS_PACKING) && localShadowCachingEnabled && gg_shadow_perlight_layout != 0)
					{
						wi::vector<uint64_t> ggKeys(vis.shadow_packer.rects.size());
						for (size_t k = 0; k < ggKeys.size(); ++k)
						{
							const int id = vis.shadow_packer.rects[k].id;
							ggKeys[k] = (id < 0) ? ~0ull : (uint64_t)vis.scene->lights.GetEntity(uint32_t(id));
						}
						gg_localShadowStickyKept = 0;
						if (!gg_atlasGrow && !gg_atlasShrink
							&& gg_StickyPlaceShadowRects(vis.shadow_packer.rects, ggKeys, (int)shadowMapAtlas.desc.width, (int)shadowMapAtlas.desc.height))
						{
							ggAssignPackedRects();
						}
						gg_stickyPrev.clear();
						for (size_t k = 0; k < ggKeys.size(); ++k)
						{
							const wi::rectpacker::Rect& r = vis.shadow_packer.rects[k];
							if (r.was_packed)
								gg_stickyPrev.push_back({ ggKeys[k], r.x, r.y, r.w, r.h });
						}
					}
					else if (vis.flags & Visibility::ALLOW_SHADOW_ATLAS_PACKING)
					{
						gg_stickyPrev.clear();
						gg_localShadowStickyKept = 0;
					}

					break;
				}
				else
				{
					iterative_scaling *= 0.5f;
				}
			}
			else
			{
				iterative_scaling = 0.0; //PE: fix - endless loop if some lights do not have shadows.
			}
		}
		// --- GG Phase 2: static-cache decision. Detect any structural change in the granted local-shadow
		// layout since the last rendered frame. If unchanged, DrawShadowmaps LOADs the atlas and skips
		// re-rendering the cached local shadows. Any change -> one full-render frame that repopulates.
		// GGMAX BR-0034: only the main visibility decides (a reflection / render-to-texture visibility reaches this block
		// when it rains - the rain blocker - and must not overwrite the main view's cache state).
		if (!(vis.flags & Visibility::ALLOW_SHADOW_ATLAS_PACKING))
		{
			// not the main view: leave the decision alone
		}
		else if (localShadowCachingEnabled && localBudgetActive)
		{
			static wi::vector<LocalShadowSlot> cur;
			cur.clear();
			for (uint32_t li : vis.visibleLights)
			{
				const LightComponent& L = vis.scene->lights[li];
				if (L.IsInactive() || !L.IsCastingShadow() || L.IsStatic())
					continue;
				const auto lt = L.GetType();
				if (lt != LightComponent::POINT && lt != LightComponent::SPOT && lt != LightComponent::RECTANGLE)
					continue;
				if (localGranted[li] == 0)
					continue; // denied by the budget -> not cached
				const wi::rectpacker::Rect& r = vis.visibleLightShadowRects[li];
				if (r.w <= 0)
					continue; // did not pack
				LocalShadowSlot s;
				s.ent = vis.scene->lights.GetEntity(li);
				s.rx = r.x; s.ry = r.y; s.rw = r.w; s.rh = r.h;
				s.pos = L.position; s.range = L.GetRange();
				s.dir = L.direction; s.cone = L.outerConeAngle; // 2.07c: rotation/cone edits must invalidate
				s.rot = L.rotation; s.length = L.length; s.height = L.height; s.type = (int)lt; // BR-0034: roll / rect size / type feed the shadow camera
				s.ds = gg_light_doublesided_shadows && L.IsDoubleSidedShadow(); // GGMAX 2026-12-08: ticking Double-Sided Shadows must re-render the map
				s.bias = L.GetShadowBiasLevel(); // GGMAX 2026-12-09: moving a light's Spotlight Bias slider must re-render its map
				cur.push_back(s);
			}
			std::sort(cur.begin(), cur.end(),
				[](const LocalShadowSlot& a, const LocalShadowSlot& b) { return a.ent < b.ent; });
			const bool perLightLayout = gg_shadow_perlight_layout != 0;
			// GGMAX BR-0034 part A: take in the light-seen feedback the main culling wrote GetBufferCount() frames ago (this
			// buffer index; its GPU work is complete). No usable feedback -> every light counts as seen.
			ggLightSeenFeedbackFrame = ~0ull;
			if (perLightLayout && gg_shadow_unseen_skip != 0)
			{
				const uint32_t ggIdx = device->GetBufferIndex();
				const GGLightSeenSnap& snap = ggLightSeenSnap[ggIdx];
				const uint32_t* bits = (const uint32_t*)ggLightSeenReadback[ggIdx].mapped_data;
				const uint64_t now = device->GetFrameCount();
				if (snap.dispatched && snap.scene == vis.scene && bits != nullptr && bits[SHADER_ENTITY_TILE_BUCKET_COUNT] == 1u
					&& snap.frame < now
					&& now - snap.frame <= (uint64_t)GraphicsDevice::GetBufferCount() + 1)
				{
					ggLightSeenFeedbackFrame = snap.frame;
					ggLightTested.clear();
					if (ggLightLastSeen.size() > 4096)
						ggLightLastSeen.clear(); // deleted lights pile up over a long session; a reset only costs grace frames
					for (uint32_t s = 0; s < SHADER_ENTITY_COUNT; ++s)
					{
						const Entity e = snap.ent[s];
						if (e == INVALID_ENTITY)
							continue;
						ggLightTested.push_back(e);
						const bool seen = ((bits[s / 32] >> (s % 32)) & 1u) != 0;
						auto it = ggLightLastSeen.find(e);
						if (seen || it == ggLightLastSeen.end())
							ggLightLastSeen[e] = snap.frame; // seen now, or first time tested (grace period)
					}
					std::sort(ggLightTested.begin(), ggLightTested.end());
				}
			}
			bool changed = localShadowInvalidate
				|| localShadowCacheAtlasW != shadowMapAtlas.desc.width
				|| localShadowCacheAtlasH != shadowMapAtlas.desc.height
				// GGMAX BR-0034: the cache is adopted every frame now, so a decision DrawShadowmaps never consumed
				// (texels never rendered) must not be trusted by the next one.
				|| (perLightLayout && localShadowDecisionFrame != ~0ull && localShadowDrawnDecision != localShadowDecisionFrame)
				// ... and frames with no decision at all (no visible lights / shadows off) let casters move unobserved
				|| (perLightLayout && localShadowDecisionFrame != ~0ull && localShadowDecisionFrame + 1 != device->GetFrameCount())
				|| (!perLightLayout && cur.size() != localShadowCache.size());
			// GGMAX BR-0034: per light. A slot equal to last frame's (same entity, rect, pose) keeps its texels; any other
			// slot re-renders ALONE (it joins the dirty set). Both lists are sorted by entity. Lights that left are simply
			// dropped - their rect is free and nobody samples it.
			wi::vector<wi::ecs::Entity> ggLayoutDirty;
			if (!changed)
			{
				size_t j = 0;
				for (size_t i = 0; i < cur.size(); ++i)
				{
					const LocalShadowSlot& a = cur[i];
					while (j < localShadowCache.size() && localShadowCache[j].ent < a.ent)
						++j;
					bool same = false;
					if (j < localShadowCache.size() && localShadowCache[j].ent == a.ent)
					{
						const LocalShadowSlot& b = localShadowCache[j];
						same = !(a.rx != b.rx || a.ry != b.ry || a.rw != b.rw || a.rh != b.rh
							|| a.pos.x != b.pos.x || a.pos.y != b.pos.y || a.pos.z != b.pos.z || a.range != b.range
							|| a.dir.x != b.dir.x || a.dir.y != b.dir.y || a.dir.z != b.dir.z || a.cone != b.cone
							|| a.rot.x != b.rot.x || a.rot.y != b.rot.y || a.rot.z != b.rot.z || a.rot.w != b.rot.w
							|| a.length != b.length || a.height != b.height || a.type != b.type || a.ds != b.ds || a.bias != b.bias);
					}
					if (!same)
						ggLayoutDirty.push_back(a.ent);
				}
				if (!perLightLayout && !ggLayoutDirty.empty())
					changed = true; // old behaviour: any difference re-renders everything
			}
			// GGMAX 2.07d: dynamic CASTERS invalidate the cache too — the slots above key the
			// LIGHTS' state, but a shadow-casting object moving inside a granted light's range
			// changes that light's shadow content (user repro: box moved under the spot, its
			// shadow stayed at the old position until the LIGHT was nudged). An object counts as
			// moved when its world matrix differs from last frame's; the light sphere is expanded
			// by the translation delta so an object that just LEFT the range still invalidates.
			// Note: bone-only animation (idling character) does not change the object matrix and
			// is NOT detected here — a known Phase 2 limitation, masked in practice by rect churn.
			// ★★★ GGMAX 3.30: PER-LIGHT, not all-or-nothing.
			//
			// This loop always knew which light the moved caster was near; it just discarded the
			// answer and set one global flag, so a single turning wheel re-rendered every shadow in
			// the level for the length of its animation.
			//
			// ⚠ The early-exit is deliberately gone: it used to stop at the FIRST intersection, which
			// is all a global bool needed. A dirty SET has to see them all. The cost is movers x slots
			// with slots capped by the local-shadow budget (a dozen or so), and it stops early once
			// every slot is already dirty - the worst case is no worse than the old full re-render it
			// replaces.
			localShadowDirty.clear();
			localShadowPartialOk.clear();
			if (!changed)
				localShadowDirty = ggLayoutDirty; // GGMAX BR-0034: slots whose own rect/pose changed
			// GGMAX BR-0034: last frame's "renderable shadow caster" flag per object, and its object count. A caster hidden,
			// shown, or switched to/from casting counts as MOVED; a change in the object count (add / delete) refreshes every
			// cached local shadow. Camera churn used to repair both; a light can stay cached for a long time now.
			static wi::vector<uint8_t> ggCastPrev;
			const size_t ggObjN = vis.scene->objects.GetCount();
			const bool ggObjCountChanged = perLightLayout && ggCastPrev.size() != ggObjN;
			if (!changed && !cur.empty() && !ggObjCountChanged
				&& vis.scene->matrix_objects.size() == vis.scene->objects.GetCount()
				&& vis.scene->matrix_objects_prev.size() == vis.scene->objects.GetCount())
			{
				for (size_t i = 0; i < vis.scene->aabb_objects.size(); ++i)
				{
					const ObjectComponent& object = vis.scene->objects[i];
					const bool castNow = object.IsRenderable() && object.IsCastingShadow();
					const bool castPrev = (perLightLayout && i < ggCastPrev.size()) ? (ggCastPrev[i] != 0) : castNow;
					if (!castNow && !castPrev)
						continue;
					const XMFLOAT4X4& mNow = vis.scene->matrix_objects[i];
					const XMFLOAT4X4& mPrev = vis.scene->matrix_objects_prev[i];
					if (castNow == castPrev && std::memcmp(&mNow, &mPrev, sizeof(XMFLOAT4X4)) == 0)
						continue; // did not move (and was not hidden / shown)
					const float dx = mNow._41 - mPrev._41;
					const float dy = mNow._42 - mPrev._42;
					const float dz = mNow._43 - mPrev._43;
					const float delta = std::sqrt(dx * dx + dy * dy + dz * dz);
					const AABB& aabb = vis.scene->aabb_objects[i];
					for (const LocalShadowSlot& s : cur)
					{
						Sphere sph(s.pos, s.range + delta);
						if (sph.intersects(aabb) && !gg_IsLocalShadowDirty(s.ent))
						{
							if (perLightLayout && gg_IsLightUnseen(s.ent))
							{
								gg_MarkUnseenStale(s.ent); // BR-0034 part A: nobody sees its light - keep the cached map
								continue;
							}
							localShadowDirty.push_back(s.ent);
							localShadowPartialOk.push_back(s.ent); // BR-0034: caster-dirty -> may render culled
						}
					}
					if (localShadowDirty.size() >= cur.size())
						break; // every slot already dirty - nothing further to learn this frame
				}
			}
			else if (!changed && !cur.empty() && ggObjCountChanged)
			{
				// GGMAX BR-0034: an object was added or removed (indices may have shifted), so the per-object test cannot be
				// trusted this frame - refresh every cached local shadow (complete renders).
				// They render culled (partial-ok, then one complete render once the count settles), so a level that spawns
				// objects every frame pays what the old culled full re-render cost, not more.
				for (const LocalShadowSlot& s : cur)
					if (!gg_IsLocalShadowDirty(s.ent))
					{
						if (perLightLayout && gg_IsLightUnseen(s.ent))
						{
							gg_MarkUnseenStale(s.ent); // BR-0034 part A
							continue;
						}
						localShadowDirty.push_back(s.ent);
						localShadowPartialOk.push_back(s.ent);
					}
			}
			ggCastPrev.resize(ggObjN);
			for (size_t i = 0; i < ggObjN; ++i)
				ggCastPrev[i] = (vis.scene->objects[i].IsRenderable() && vis.scene->objects[i].IsCastingShadow()) ? 1 : 0;
			// GGMAX BR-0034: a light rendered CULLED last frame (caster-dirty) that is not caster-dirty again now gets one
			// complete render before the cache serves it.
			if (!changed && perLightLayout)
			{
				for (wi::ecs::Entity e : localShadowIncomplete)
				{
					if (gg_IsLocalShadowPartialOk(e) || gg_IsLocalShadowDirty(e))
						continue;
					for (const LocalShadowSlot& s : cur)
						if (s.ent == e)
						{
							// BR-0034 part A: NEVER skipped, seen or not - a culled render cleared faces it did not draw, and
							// an unseen light must not park a map with blank faces (it would light through walls on reveal).
							localShadowDirty.push_back(e);
							break;
						}
				}
			}
			// Switch off the per-light path and a moved caster means what it used to: everything.
			if (gg_shadow_perlight_invalidate == 0 && !localShadowDirty.empty())
			{
				changed = true;
				localShadowDirty.clear();
			}
			// ★ REFRESH FLOOR. Force one slot per rotation regardless of what the detector thinks,
			// so a shadow that is stale for ANY reason repairs itself in bounded time instead of
			// persisting. This is what makes the per-light path safe to ship without also proving the
			// clear pass and the render loop agree on every path - see the long note at the top.
			if (!changed && !cur.empty() && gg_shadow_refresh_floor > 0)
			{
				GraphicsDevice* ggdev = wi::graphics::GetDevice();
				if (ggdev != nullptr && (ggdev->GetFrameCount() % (uint64_t)gg_shadow_refresh_floor) == 0)
				{
					// BR-0034 part A: the floor spends its turn on the next SEEN light; all unseen -> no floor render this time.
					for (size_t ggTry = 0; ggTry < cur.size(); ++ggTry)
					{
						localShadowRefreshCursor = (localShadowRefreshCursor + 1) % (uint32_t)cur.size();
						const wi::ecs::Entity ggRefresh = cur[localShadowRefreshCursor].ent;
						if (perLightLayout && gg_IsLightUnseen(ggRefresh))
						{
							// BR-0034 part A follow-up (review 2026-11-25, Lee OK): PARK it. The floor exists to catch change the
							// detector cannot see (bone-only animation, terrain edits, layer-mask hiding), and an unseen lamp can
							// collect any amount of it - parked, it gets one complete catch-up render when its light is seen
							// again (the catch-up below, at most 4 lamps a frame), instead of waiting for the floor's cursor.
							// ONE new park per floor turn (the turn is spent on it, as the floor spent it before part A): parking
							// every unseen lamp passed would make each look-away-and-back cost a catch-up render per lamp
							// (the round-8 burst concern). Already parked -> pass over at no cost.
							if (std::find(ggUnseenStale.begin(), ggUnseenStale.end(), ggRefresh) != ggUnseenStale.end())
								continue;
							gg_MarkUnseenStale(ggRefresh);
							break;
						}
						if (!gg_IsLocalShadowDirty(ggRefresh))
							localShadowDirty.push_back(ggRefresh);
						break;
					}
				}
			}
			// BR-0034 part A: catch-up. A light whose re-render was skipped while unseen renders complete as soon as the
			// feedback sees it again; one that left the granted set (its rect is gone) or re-renders anyway is forgotten.
			gg_unseenNow = 0;
			if (!changed && perLightLayout)
			{
				for (const LocalShadowSlot& s : cur)
					if (gg_IsLightUnseen(s.ent))
						gg_unseenNow++;
				// No usable feedback this frame (a gap, not a sighting): keep everyone parked rather than reveal them all.
				const bool ggHaveFeedback = ggLightSeenFeedbackFrame != ~0ull;
				uint32_t ggRevealBudget = 4; // catch-up renders per frame - lamps revealed together (a door opening) spread out
				size_t w = 0;
				for (size_t r = 0; r < ggUnseenStale.size(); ++r)
				{
					const wi::ecs::Entity e = ggUnseenStale[r];
					bool inCur = false;
					for (const LocalShadowSlot& s : cur)
						if (s.ent == e) { inCur = true; break; }
					if (!inCur)
						continue; // drop
					if (gg_IsLocalShadowDirty(e) && !gg_IsLocalShadowPartialOk(e))
						continue; // a complete render is already on its way - drop
					if (!ggHaveFeedback || gg_IsLightUnseen(e) || ggRevealBudget == 0)
					{
						ggUnseenStale[w++] = e; // still unseen / no feedback / budget spent - keep waiting
						continue;
					}
					if (gg_IsLocalShadowDirty(e))
					{
						// dirty as partial (a caster moves near it now that it is seen): it becomes incomplete and gets its
						// complete render through that path - drop
						continue;
					}
					localShadowDirty.push_back(e); // complete render (not partial-ok)
					gg_unseenRevealTotal++;
					ggRevealBudget--;
				}
				ggUnseenStale.resize(w);
			}
			else
			{
				ggUnseenStale.clear(); // a full clear re-renders every light complete / the per-light path is off
			}
			// A structural change re-renders the whole atlas anyway, so a dirty subset is meaningless
			// and would only cause the clear pass and the render loop to reason about stale entities.
			if (changed)
			{
				localShadowDirty.clear();
				localShadowPartialOk.clear(); // a full clear renders every light complete
			}
			if (!perLightLayout)
				localShadowPartialOk.clear();
			localShadowIncomplete = localShadowPartialOk; // BR-0034: rendered culled this frame
			localAtlasFullClear = changed;
			if (changed)
			{
				gg_localShadowFullClearTotal++; // GGMAX BR-0006: harness readout SHADOW_LOCAL_FULLCLEARS_TOTAL
				localShadowCache = cur; // this frame re-renders the whole set -> adopt as the cached layout
				localShadowCacheAtlasW = shadowMapAtlas.desc.width;
				localShadowCacheAtlasH = shadowMapAtlas.desc.height;
				localShadowInvalidate = false;
			}
			else if (perLightLayout)
			{
				// GGMAX BR-0034: every slot is now either unchanged (texels valid) or dirty (re-rendered this frame), so
				// this frame's layout IS what the atlas will hold - adopt it.
				localShadowCache = cur;
			}
			localShadowDecisionFrame = device->GetFrameCount();
		}
		else
		{
			localAtlasFullClear = false;
			localShadowInvalidate = true; // re-enabling caching starts with a clean full clear
		}
		wi::profiler::EndRange(range);
	}

	wi::profiler::EndRange(range); // Frustum Culling
}
void UpdatePerFrameData(
	Scene& scene,
	const Visibility& vis,
	FrameCB& frameCB,
	float dt
)
{
	// GGMAX 1.67: latch last frame's main-camera poly count (all of last frame's render
	// jobs completed before this frame's update began, so this is a clean frame boundary):
	gg_polycount_frame = gg_polycount_accum.exchange(0, std::memory_order_relaxed);

	// Calculate volumetric cloud shadow data:
	if (vis.scene->weather.IsVolumetricClouds() && vis.scene->weather.IsVolumetricCloudsCastShadow())
	{
		if (!textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW].IsValid())
		{
			TextureDesc desc;
			desc.type = TextureDesc::Type::TEXTURE_2D;
			desc.width = 512;
			desc.height = 512;
			desc.format = Format::R11G11B10_FLOAT;
			desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
			desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
			device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW]);
			device->SetName(&textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW], "textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW]");
			device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW_GAUSSIAN_TEMP]);
			device->SetName(&textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW_GAUSSIAN_TEMP], "textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW_GAUSSIAN_TEMP]");
		}

		const float cloudShadowSnapLength = 5000.0f;
		const float cloudShadowExtent = 10000.0f; // The cloud shadow bounding box size
		const float cloudShadowNearPlane = 0.0f;
		const float cloudShadowFarPlane = cloudShadowExtent * 2.0;

		const float metersToSkyUnit = 0.001f; // Engine units are in meters (must be same as globals.hlsli)
		const float skyUnitToMeters = 1.0f / metersToSkyUnit;

		XMVECTOR atmosphereCenter = XMLoadFloat3(&vis.scene->weather.atmosphereParameters.planetCenter);
		XMVECTOR sunDirection = XMLoadFloat3(&vis.scene->weather.sunDirection);
		const float planetRadius = vis.scene->weather.atmosphereParameters.bottomRadius;

		// Point on the surface of the planet relative to camera position and planet normal
		XMVECTOR lookAtPosition = XMVector3Normalize(vis.camera->GetEye() - (atmosphereCenter * skyUnitToMeters));
		lookAtPosition = (atmosphereCenter + lookAtPosition * planetRadius) * skyUnitToMeters;

		// Snap with user defined value
		lookAtPosition = XMVectorFloor(XMVectorAdd(lookAtPosition, XMVectorReplicate(0.5f * cloudShadowSnapLength)) / cloudShadowSnapLength) * cloudShadowSnapLength;

		XMVECTOR lightPosition = lookAtPosition + sunDirection * cloudShadowExtent; // far plane not needed here

		const XMMATRIX lightRotation = XMMatrixRotationQuaternion(XMLoadFloat4(&scene.weather.stars_rotation_quaternion)); // We only care about prioritized directional light anyway
		const XMVECTOR up = XMVector3TransformNormal(XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f), lightRotation);

		XMMATRIX cloudShadowProjection = XMMatrixOrthographicOffCenterLH(-cloudShadowExtent, cloudShadowExtent, -cloudShadowExtent, cloudShadowExtent, cloudShadowNearPlane, cloudShadowFarPlane);
		XMMATRIX cloudShadowView = XMMatrixLookAtLH(lightPosition, lookAtPosition, up);

		XMMATRIX cloudShadowLightSpaceMatrix = XMMatrixMultiply(cloudShadowView, cloudShadowProjection);
		XMMATRIX cloudShadowLightSpaceMatrixInverse = XMMatrixInverse(nullptr, cloudShadowLightSpaceMatrix);

		XMStoreFloat4x4(&frameCB.cloudShadowLightSpaceMatrix, cloudShadowLightSpaceMatrix);
		XMStoreFloat4x4(&frameCB.cloudShadowLightSpaceMatrixInverse, cloudShadowLightSpaceMatrixInverse);
		frameCB.cloudShadowFarPlaneKm = cloudShadowFarPlane * metersToSkyUnit;
		frameCB.texture_volumetricclouds_shadow_index = device->GetDescriptorIndex(&textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW], SubresourceType::SRV);
	}

	if (scene.weather.IsRealisticSky() && !textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT].IsValid())
	{
		TextureDesc desc;
		desc.type = TextureDesc::Type::TEXTURE_2D;
		desc.width = 256;
		desc.height = 64;
		desc.format = Format::R16G16B16A16_FLOAT;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT]);
		device->SetName(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], "textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT]");

		desc.type = TextureDesc::Type::TEXTURE_2D;
		desc.width = 32;
		desc.height = 32;
		desc.format = Format::R16G16B16A16_FLOAT;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT]);
		device->SetName(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], "textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT]");

		desc.type = TextureDesc::Type::TEXTURE_2D;
		desc.width = 192;
		desc.height = 104;
		desc.format = Format::R16G16B16A16_FLOAT;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT]);
		device->SetName(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT], "textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT]");

		desc.type = TextureDesc::Type::TEXTURE_2D;
		desc.width = 1;
		desc.height = 1;
		desc.format = Format::R16G16B16A16_FLOAT;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT]);
		device->SetName(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT], "textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT]");

		desc.type = TextureDesc::Type::TEXTURE_3D;
		desc.width = 32;
		desc.height = 32;
		desc.depth = 32;
		desc.format = Format::R16G16B16A16_FLOAT;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&desc, nullptr, &textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT]);
		device->SetName(&textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT], "textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT]");
	}

	// Update CPU-side frame constant buffer:
	frameCB.delta_time = dt * GetGameSpeed();
	frameCB.time_previous = frameCB.time;
	frameCB.time += frameCB.delta_time;
	frameCB.frame_count = (uint)device->GetFrameCount();
	frameCB.blue_noise_phase = (frameCB.frame_count & 0xFF) * 1.6180339887f;

	frameCB.vxgi.max_distance = scene.vxgi.maxDistance;
	frameCB.vxgi.resolution = GetVXGIEnabled() ? (uint)scene.vxgi.res : 0;
	frameCB.vxgi.resolution_rcp = GetVXGIEnabled() ? 1.0f / (float)frameCB.vxgi.resolution : 0; //PE: was inf.
	frameCB.vxgi.stepsize = scene.vxgi.rayStepSize;
	frameCB.vxgi.texture_radiance = device->GetDescriptorIndex(&scene.vxgi.radiance, SubresourceType::SRV);
	frameCB.vxgi.texture_sdf = device->GetDescriptorIndex(&scene.vxgi.sdf, SubresourceType::SRV);
	for (uint i = 0; i < VXGI_CLIPMAP_COUNT; ++i)
	{
		frameCB.vxgi.clipmaps[i].center = scene.vxgi.clipmaps[i].center;
		frameCB.vxgi.clipmaps[i].voxelSize = scene.vxgi.clipmaps[i].voxelsize;
	}

	frameCB.giboost_packed = wi::math::pack_half2(GetGIBoost(), std::min(std::max(gg_sun_shadow_feather, 0.0f), 1000.0f)); // y: GGMAX BR-0063 round 6 (shadowHF.hlsli gg_sun_feather_scale)

	if (scene.weather.rain_amount > 0)
	{
		frameCB.rain_blocker_mad_prev = frameCB.rain_blocker_mad;
		frameCB.rain_blocker_matrix_prev = frameCB.rain_blocker_matrix;
		frameCB.rain_blocker_matrix_inverse_prev = frameCB.rain_blocker_matrix_inverse;
		frameCB.rain_blocker_mad = XMFLOAT4(
			float(vis.rain_blocker_shadow_rect.w) / float(shadowMapAtlas.desc.width),
			float(vis.rain_blocker_shadow_rect.h) / float(shadowMapAtlas.desc.height),
			float(vis.rain_blocker_shadow_rect.x) / float(shadowMapAtlas.desc.width),
			float(vis.rain_blocker_shadow_rect.y) / float(shadowMapAtlas.desc.height)
		);
		SHCAM shcam;
		CreateDirLightShadowCams(vis.scene->rain_blocker_dummy_light, *vis.camera, &shcam, 1, vis.rain_blocker_shadow_rect);
		XMStoreFloat4x4(&frameCB.rain_blocker_matrix, shcam.view_projection);
		XMStoreFloat4x4(&frameCB.rain_blocker_matrix_inverse, XMMatrixInverse(nullptr, shcam.view_projection));
	}

	frameCB.temporalaa_samplerotation = 0;
	if (GetTemporalAAEnabled())
	{
		uint x = frameCB.frame_count % 4;
		uint y = frameCB.frame_count / 4;
		frameCB.temporalaa_samplerotation = (x & 0x000000FF) | ((y & 0x000000FF) << 8);
	}

	frameCB.capsuleshadow_fade_angle = uint32_t(XMConvertFloatToHalf(CAPSULE_SHADOW_FADE)) | uint32_t(XMConvertFloatToHalf(std::max(0.001f, CAPSULE_SHADOW_ANGLE * 0.5f))) << 16u;
	frameCB.gg_shadow_receiver_bias = gg_shadow_receiver_bias; // GGMAX 1.57
	frameCB.gg_debugvis = gg_debugvis; // GGMAX 1.62 tangent-vis

	frameCB.options = 0;
	if (gg_dx11_light_falloff)
	{
		frameCB.options |= OPTION_BIT_GG_DX11_LIGHT_FALLOFF; // GGMAX 2.10
	}
	if (gg_dx11_fog_curve)
	{
		frameCB.options |= OPTION_BIT_GG_DX11_FOG_CURVE; // GGMAX 3.114
	}
	if (!gg_spot_cull_tight)
	{
		frameCB.options |= OPTION_BIT_GG_SPOT_CULL_STOCK; // GGMAX 2026-12-09 (A/B only)
	}
	// GGMAX 3.33: tell the shader whether the transparent shadow atlas is real. When it is not,
	// the fetch samples white and multiplies by 1 - pure waste, 16 times per light per pixel.
	if (gg_transparent_shadows)
	{
		frameCB.options |= OPTION_BIT_TRANSPARENTSHADOWS_ENABLED;
	}
	// GGMAX 3.31a: Super Quick -> single-tap shadow filtering (see shadowHF.hlsli).
	if (gg_super_quick_objects != 0)
	{
		frameCB.options |= OPTION_BIT_GG_FAST_SHADOWS;
	}
	if (gg_weapon_shadow)
	{
		frameCB.options |= OPTION_BIT_GG_WEAPON_SHADOW; // GGMAX 2.14
	}
	if (GetTemporalAAEnabled())
	{
		frameCB.options |= OPTION_BIT_TEMPORALAA_ENABLED;
	}
	if (GetVXGIEnabled())
	{
		frameCB.options |= OPTION_BIT_VXGI_ENABLED;
	}
	if (GetVXGIReflectionsEnabled())
	{
		frameCB.options |= OPTION_BIT_VXGI_REFLECTIONS_ENABLED;
	}
	if (vis.scene->weather.IsRealisticSky())
	{
		frameCB.options |= OPTION_BIT_REALISTIC_SKY;
	}
	if (vis.scene->weather.IsOverrideFogColor())
	{
		frameCB.options |= OPTION_BIT_OVERRIDE_FOG_COLOR;
	}
	if (vis.scene->weather.IsHeightFog())
	{
		frameCB.options |= OPTION_BIT_HEIGHT_FOG;
	}
	if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING) && GetRaytracedShadowsEnabled() && !IsWireRender())
	{
		frameCB.options |= OPTION_BIT_RAYTRACED_SHADOWS;
		frameCB.options |= OPTION_BIT_SHADOW_MASK;
	}
	if (GetScreenSpaceShadowsEnabled() && !IsWireRender())
	{
		frameCB.options |= OPTION_BIT_SHADOW_MASK;
	}
	if (GetSurfelGIEnabled())
	{
		frameCB.options |= OPTION_BIT_SURFELGI_ENABLED;
	}
	if (IsDisableAlbedoMaps())
	{
		frameCB.options |= OPTION_BIT_DISABLE_ALBEDO_MAPS;
	}
	if (IsWireRender())
	{
		frameCB.options |= OPTION_BIT_DISABLE_SHADOWMAPS;
	}
	if (IsForceDiffuseLighting())
	{
		frameCB.options |= OPTION_BIT_FORCE_DIFFUSE_LIGHTING;
	}
	if (IsDebugNormalVis())
	{
		frameCB.options |= OPTION_BIT_DEBUG_NORMAL_VIS;
	}
	if (vis.scene->weather.IsVolumetricCloudsCastShadow() && vis.scene->weather.IsVolumetricClouds())
	{
		frameCB.options |= OPTION_BIT_VOLUMETRICCLOUDS_CAST_SHADOW;
	}
	if (vis.scene->weather.skyMap.IsValid() && !has_flag(vis.scene->weather.skyMap.GetTexture().desc.misc_flags, ResourceMiscFlag::TEXTURECUBE))
	{
		frameCB.options |= OPTION_BIT_STATIC_SKY_SPHEREMAP;
	}
	if (vis.scene->weather.IsRealisticSkyAerialPerspective() && vis.scene->weather.IsRealisticSky())
	{
		frameCB.options |= OPTION_BIT_REALISTIC_SKY_AERIAL_PERSPECTIVE;
	}
	if (vis.scene->weather.IsRealisticSkyHighQuality() && vis.scene->weather.IsRealisticSky())
	{
		frameCB.options |= OPTION_BIT_REALISTIC_SKY_HIGH_QUALITY;
	}
	if (vis.scene->weather.IsRealisticSkyReceiveShadow() && vis.scene->weather.IsRealisticSky())
	{
		frameCB.options |= OPTION_BIT_REALISTIC_SKY_RECEIVE_SHADOW;
	}
	if (vis.scene->weather.IsVolumetricCloudsReceiveShadow() && vis.scene->weather.IsVolumetricClouds())
	{
		frameCB.options |= OPTION_BIT_VOLUMETRICCLOUDS_RECEIVE_SHADOW;
	}
	if (IsCapsuleShadowEnabled())
	{
		frameCB.options |= OPTION_BIT_CAPSULE_SHADOW_ENABLED;
	}

	frameCB.scene = vis.scene->shaderscene;

	frameCB.texture_random64x64_index = device->GetDescriptorIndex(wi::texturehelper::getRandom64x64(), SubresourceType::SRV);
	frameCB.texture_bluenoise_index = device->GetDescriptorIndex(wi::texturehelper::getBlueNoise(), SubresourceType::SRV);
	frameCB.texture_sheenlut_index = device->GetDescriptorIndex(&textures[TEXTYPE_2D_SHEENLUT], SubresourceType::SRV);
	frameCB.texture_skyviewlut_index = device->GetDescriptorIndex(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT], SubresourceType::SRV);
	frameCB.texture_transmittancelut_index = device->GetDescriptorIndex(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], SubresourceType::SRV);
	frameCB.texture_multiscatteringlut_index = device->GetDescriptorIndex(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], SubresourceType::SRV);
	frameCB.texture_skyluminancelut_index = device->GetDescriptorIndex(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT], SubresourceType::SRV);
	frameCB.texture_cameravolumelut_index = device->GetDescriptorIndex(&textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT], SubresourceType::SRV);
	frameCB.texture_wind_index = device->GetDescriptorIndex(&textures[TEXTYPE_3D_WIND], SubresourceType::SRV);
	frameCB.texture_wind_prev_index = device->GetDescriptorIndex(&textures[TEXTYPE_3D_WIND_PREV], SubresourceType::SRV);
	frameCB.texture_caustics_index = device->GetDescriptorIndex(&textures[TEXTYPE_2D_CAUSTICS], SubresourceType::SRV);

	// See if indirect debug buffer needs to be resized:
	if (indirectDebugStatsReadback_available[device->GetBufferIndex()] && indirectDebugStatsReadback[device->GetBufferIndex()].mapped_data != nullptr)
	{
		const IndirectDrawArgsInstanced* indirectDebugStats = (const IndirectDrawArgsInstanced*)indirectDebugStatsReadback[device->GetBufferIndex()].mapped_data;
		const uint64_t required_debug_buffer_size = sizeof(IndirectDrawArgsInstanced) + (sizeof(XMFLOAT4) + sizeof(XMFLOAT4)) * clamp(indirectDebugStats->VertexCountPerInstance, 0u, 4000000u);
		if (buffers[BUFFERTYPE_INDIRECT_DEBUG_0].desc.size < required_debug_buffer_size)
		{
			GPUBufferDesc bd;
			bd.size = required_debug_buffer_size;
			bd.bind_flags = BindFlag::VERTEX_BUFFER | BindFlag::UNORDERED_ACCESS;
			bd.misc_flags = ResourceMiscFlag::BUFFER_RAW | ResourceMiscFlag::INDIRECT_ARGS;
			device->CreateBufferZeroed(&bd, &buffers[BUFFERTYPE_INDIRECT_DEBUG_0]);
			device->SetName(&buffers[BUFFERTYPE_INDIRECT_DEBUG_0], "buffers[BUFFERTYPE_INDIRECT_DEBUG_0]");
			device->CreateBufferZeroed(&bd, &buffers[BUFFERTYPE_INDIRECT_DEBUG_1]);
			device->SetName(&buffers[BUFFERTYPE_INDIRECT_DEBUG_1], "buffers[BUFFERTYPE_INDIRECT_DEBUG_1]");
			std::memset(indirectDebugStatsReadback_available, 0, sizeof(indirectDebugStatsReadback_available));
		}
	}

	// Indirect debug buffers: 0 is always WRITE, 1 is always READ
	std::swap(buffers[BUFFERTYPE_INDIRECT_DEBUG_0], buffers[BUFFERTYPE_INDIRECT_DEBUG_1]);
	frameCB.indirect_debugbufferindex = device->GetDescriptorIndex(&buffers[BUFFERTYPE_INDIRECT_DEBUG_0], SubresourceType::UAV);

	// Note: shadow maps always assumed to be valid to avoid shader branching logic
	const Texture& shadowMap = shadowMapAtlas.IsValid() ? shadowMapAtlas : *wi::texturehelper::getBlack();
	const Texture& shadowMapTransparent = shadowMapAtlas_Transparent.IsValid() ? shadowMapAtlas_Transparent : *wi::texturehelper::getWhite();
	frameCB.texture_shadowatlas_index = device->GetDescriptorIndex(&shadowMap, SubresourceType::SRV);
	frameCB.texture_shadowatlas_transparent_index = device->GetDescriptorIndex(&shadowMapTransparent, SubresourceType::SRV);
	frameCB.shadow_atlas_resolution.x = shadowMap.desc.width;
	frameCB.shadow_atlas_resolution.y = shadowMap.desc.height;
	frameCB.shadow_atlas_resolution_rcp.x = 1.0f / frameCB.shadow_atlas_resolution.x;
	frameCB.shadow_atlas_resolution_rcp.y = 1.0f / frameCB.shadow_atlas_resolution.y;

	// Create volumetric cloud static resources if needed:
	if (scene.weather.IsVolumetricClouds() && !texture_shapeNoise.IsValid())
	{
		TextureDesc shape_desc;
		shape_desc.type = TextureDesc::Type::TEXTURE_3D;
		shape_desc.width = 64;
		shape_desc.height = 64;
		shape_desc.depth = 64;
		shape_desc.mip_levels = 6;
		shape_desc.format = Format::R8G8B8A8_UNORM;
		shape_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		shape_desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&shape_desc, nullptr, &texture_shapeNoise);
		device->SetName(&texture_shapeNoise, "texture_shapeNoise");

		for (uint32_t i = 0; i < texture_shapeNoise.GetDesc().mip_levels; ++i)
		{
			int subresource_index;
			subresource_index = device->CreateSubresource(&texture_shapeNoise, SubresourceType::SRV, 0, 1, i, 1);
			assert(subresource_index == i);
			subresource_index = device->CreateSubresource(&texture_shapeNoise, SubresourceType::UAV, 0, 1, i, 1);
			assert(subresource_index == i);
		}

		TextureDesc detail_desc;
		detail_desc.type = TextureDesc::Type::TEXTURE_3D;
		detail_desc.width = 32;
		detail_desc.height = 32;
		detail_desc.depth = 32;
		detail_desc.mip_levels = 6;
		detail_desc.format = Format::R8G8B8A8_UNORM;
		detail_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		detail_desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&detail_desc, nullptr, &texture_detailNoise);
		device->SetName(&texture_detailNoise, "texture_detailNoise");

		for (uint32_t i = 0; i < texture_detailNoise.GetDesc().mip_levels; ++i)
		{
			int subresource_index;
			subresource_index = device->CreateSubresource(&texture_detailNoise, SubresourceType::SRV, 0, 1, i, 1);
			assert(subresource_index == i);
			subresource_index = device->CreateSubresource(&texture_detailNoise, SubresourceType::UAV, 0, 1, i, 1);
			assert(subresource_index == i);
		}

		TextureDesc texture_desc;
		texture_desc.type = TextureDesc::Type::TEXTURE_2D;
		texture_desc.width = 128;
		texture_desc.height = 128;
		texture_desc.format = Format::R8G8B8A8_UNORM;
		texture_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		texture_desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
		device->CreateTexture(&texture_desc, nullptr, &texture_curlNoise);
		device->SetName(&texture_curlNoise, "texture_curlNoise");

		texture_desc.width = 1024;
		texture_desc.height = 1024;
		texture_desc.format = Format::R8G8B8A8_UNORM;
		device->CreateTexture(&texture_desc, nullptr, &texture_weatherMap);
		device->SetName(&texture_weatherMap, "texture_weatherMap");

	}
	else if (!scene.weather.IsVolumetricClouds() && texture_shapeNoise.IsValid())
	{
		// GGMAX: free the cloud noise statics (~5.4 MB) when clouds are off — upstream never
		// releases them. Deferred-destroy makes this safe mid-frame; the precompute flag reset
		// regenerates them on the next enable via the existing one-time pass.
		texture_shapeNoise = {};
		texture_detailNoise = {};
		texture_curlNoise = {};
		texture_weatherMap = {};
		volumetric_clouds_precomputed = false;
	}

	// Fill Entity Array with decals + envprobes + lights in the frustum:
	uint envprobearray_offset = 0;
	uint envprobearray_count = 0;
	uint lightarray_offset_directional = 0;
	uint lightarray_count_directional = 0;
	uint lightarray_offset_spot = 0;
	uint lightarray_count_spot = 0;
	uint lightarray_offset_point = 0;
	uint lightarray_count_point = 0;
	uint lightarray_offset_rect = 0;
	uint lightarray_count_rect = 0;
	uint lightarray_offset = 0;
	uint lightarray_count = 0;
	uint decalarray_offset = 0;
	uint decalarray_count = 0;
	uint forcefieldarray_offset = 0;
	uint forcefieldarray_count = 0;
	frameCB.entity_culling_count = 0;
	{
		ShaderEntity* entityArray = frameCB.entityArray;
		float4x4* matrixArray = frameCB.matrixArray;

		uint32_t entityCounter = 0;
		uint32_t matrixCounter = 0;

		// Write decals into entity array:
		decalarray_offset = entityCounter;
		const size_t decal_iterations = std::min((size_t)MAX_SHADER_DECAL_COUNT, vis.visibleDecals.size());
		for (size_t i = 0; i < decal_iterations; ++i)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}
			if (matrixCounter >= MATRIXARRAY_COUNT)
			{
				matrixCounter--;
				break;
			}
			ShaderEntity shaderentity = {};
			XMMATRIX shadermatrix;

			const uint32_t decalIndex = vis.visibleDecals[vis.visibleDecals.size() - 1 - i]; // note: reverse order, for correct blending!
			const DecalComponent& decal = vis.scene->decals[decalIndex];

			shaderentity.layerMask = ~0u;

			Entity entity = vis.scene->decals.GetEntity(decalIndex);
			const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
			if (layer != nullptr)
			{
				shaderentity.layerMask = layer->layerMask;
			}

			shaderentity.SetType(ENTITY_TYPE_DECAL);
			if (decal.IsBaseColorOnlyAlpha())
			{
				shaderentity.SetFlags(ENTITY_FLAG_DECAL_BASECOLOR_ONLY_ALPHA);
			}
			shaderentity.position = decal.position;
			shaderentity.SetRange(decal.range);
			float emissive_mul = 1 + decal.emissive;
			shaderentity.SetColor(float4(decal.color.x * emissive_mul, decal.color.y * emissive_mul, decal.color.z * emissive_mul, decal.color.w));
			shaderentity.shadowAtlasMulAdd = decal.texMulAdd;
			shaderentity.SetConeAngleCos(decal.slopeBlendPower);
			shaderentity.SetDirection(decal.front);
			shaderentity.SetAngleScale(decal.normal_strength);
			shaderentity.SetLength(decal.displacement_strength);

			shaderentity.SetIndices(matrixCounter, 0);
			shadermatrix = XMMatrixInverse(nullptr, XMLoadFloat4x4(&decal.world));

			int texture = -1;
			if (decal.texture.IsValid())
			{
				texture = device->GetDescriptorIndex(&decal.texture.GetTexture(), SubresourceType::SRV, decal.texture.GetTextureSRGBSubresource());
			}
			int normal = -1;
			if (decal.normal.IsValid())
			{
				normal = device->GetDescriptorIndex(&decal.normal.GetTexture(), SubresourceType::SRV);
			}
			int surfacemap = -1;
			if (decal.surfacemap.IsValid())
			{
				surfacemap = device->GetDescriptorIndex(&decal.surfacemap.GetTexture(), SubresourceType::SRV);
			}
			int displacementmap = -1;
			if (decal.displacementmap.IsValid())
			{
				displacementmap = device->GetDescriptorIndex(&decal.displacementmap.GetTexture(), SubresourceType::SRV);
			}

			shadermatrix.r[0] = XMVectorSetW(shadermatrix.r[0], *(float*)&texture);
			shadermatrix.r[1] = XMVectorSetW(shadermatrix.r[1], *(float*)&normal);
			shadermatrix.r[2] = XMVectorSetW(shadermatrix.r[2], *(float*)&surfacemap);
			shadermatrix.r[3] = XMVectorSetW(shadermatrix.r[3], *(float*)&displacementmap);

			XMStoreFloat4x4(matrixArray + matrixCounter, shadermatrix);
			matrixCounter++;

			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			decalarray_count++;
		}

		// Write environment probes into entity array:
		envprobearray_offset = entityCounter;
		const size_t probe_iterations = std::min((size_t)MAX_SHADER_PROBE_COUNT, vis.visibleEnvProbes.size());
		for (size_t i = 0; i < probe_iterations; ++i)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}
			if (matrixCounter >= MATRIXARRAY_COUNT)
			{
				matrixCounter--;
				break;
			}
			ShaderEntity shaderentity = {};
			XMMATRIX shadermatrix;

			const uint32_t probeIndex = vis.visibleEnvProbes[vis.visibleEnvProbes.size() - 1 - i]; // note: reverse order, for correct blending!
			const EnvironmentProbeComponent& probe = vis.scene->probes[probeIndex];

			shaderentity = {}; // zero out!
			shaderentity.layerMask = ~0u;

			Entity entity = vis.scene->probes.GetEntity(probeIndex);
			const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
			if (layer != nullptr)
			{
				shaderentity.layerMask = layer->layerMask;
			}

			shaderentity.SetType(ENTITY_TYPE_ENVMAP);
			shaderentity.position = probe.position;
			shaderentity.SetRange(probe.range);

			shaderentity.SetIndices(matrixCounter, 0);
			shadermatrix = XMLoadFloat4x4(&probe.inverseMatrix);

			int texture = -1;
			if (probe.texture.IsValid())
			{
				texture = device->GetDescriptorIndex(&probe.texture, SubresourceType::SRV);
			}

			shadermatrix.r[0] = XMVectorSetW(shadermatrix.r[0], *(float*)&texture);
			shadermatrix.r[1] = XMVectorSetW(shadermatrix.r[1], 0);
			shadermatrix.r[2] = XMVectorSetW(shadermatrix.r[2], 0);
			shadermatrix.r[3] = XMVectorSetW(shadermatrix.r[3], 0);

			XMStoreFloat4x4(matrixArray + matrixCounter, shadermatrix);
			matrixCounter++;

			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			envprobearray_count++;
		}

		const XMFLOAT2 atlas_dim_rcp = XMFLOAT2(1.0f / float(shadowMapAtlas.desc.width), 1.0f / float(shadowMapAtlas.desc.height));

		// Write directional lights into entity array:
		lightarray_offset = entityCounter;
		lightarray_offset_directional = entityCounter;
		// GGMAX 3.129: the scene light written to each of the first 64 slots of frameCB.lights (called just before
		// each memcpy below, so a slot re-written at SHADER_ENTITY_COUNT keeps its last writer, as the GPU will)
		auto gg_record_light_slot = [&](uint32_t lightIndex) {
			const uint32_t slot = entityCounter - lightarray_offset;
			if (slot < GG_FWD_LIGHT_SLOTS)
				gg_fwd_slot_light[slot] = lightIndex;
		};
		// GGMAX BR-0034 part A: entity-array slot -> local light entity, for the main view's light-seen feedback. Read back
		// GetBufferCount() frames later (the decision reads its slot before this frame overwrites it - it runs earlier).
		const bool ggSeenRecord = (vis.flags & Visibility::ALLOW_SHADOW_ATLAS_PACKING) != 0;
		GGLightSeenSnap* ggSeenSnapW = ggSeenRecord ? &ggLightSeenSnap[device->GetBufferIndex()] : nullptr;
		if (ggSeenSnapW != nullptr)
		{
			// GGMAX 2026-12-09: before this frame overwrites the slot map, take in the debug tile stats the main culling wrote
			// GetBufferCount() frames ago into this buffer index (its GPU work is complete - the seen feedback's premise).
			{
				const uint32_t* ggStatBits = (const uint32_t*)ggLightSeenReadback[device->GetBufferIndex()].mapped_data;
				if (ggSeenSnapW->dispatched && ggSeenSnapW->scene == vis.scene && ggStatBits != nullptr
					&& ggStatBits[SHADER_ENTITY_TILE_BUCKET_COUNT] == 1u && ggStatBits[GG_TILESTAT_OFFSET + GG_TILESTAT_MARKER] == 1u)
				{
					std::scoped_lock ggStatLock(ggTileStatsLock);
					for (uint32_t k = 0; k < GG_TILESTAT_COUNT; ++k)
						ggTileStats[k] = ggStatBits[GG_TILESTAT_OFFSET + k];
					ggTileStatsPerLight.clear();
					for (uint32_t s = 0; s < SHADER_ENTITY_COUNT; ++s)
					{
						if (ggSeenSnapW->ent[s] != INVALID_ENTITY)
							ggTileStatsPerLight.push_back(std::make_pair(ggSeenSnapW->ent[s], ggStatBits[GG_TILESTAT_PERSLOT_OFFSET + s]));
					}
					ggTileStatsFrame = ggSeenSnapW->frame;
				}
			}
			ggSeenSnapW->frame = device->GetFrameCount();
			ggSeenSnapW->dispatched = false;
			ggSeenSnapW->scene = vis.scene;
			for (uint32_t s = 0; s < SHADER_ENTITY_COUNT; ++s)
				ggSeenSnapW->ent[s] = INVALID_ENTITY;
		}
		auto gg_record_seen_slot = [&](Entity e, const LightComponent& l) {
			// volumetric lamps are left untested (= always seen): their light shafts sample the shadow in mid-air
			if (ggSeenSnapW != nullptr && entityCounter < SHADER_ENTITY_COUNT)
				ggSeenSnapW->ent[entityCounter] = l.IsVolumetricsEnabled() ? INVALID_ENTITY : e;
		};
		for (uint32_t lightIndex : vis.visibleLights)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}

			const LightComponent& light = vis.scene->lights[lightIndex];
			if (light.GetType() != LightComponent::DIRECTIONAL || light.IsInactive())
				continue;

			ShaderEntity shaderentity = {};
			shaderentity.layerMask = ~0u;

			Entity entity = vis.scene->lights.GetEntity(lightIndex);
			const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
			if (layer != nullptr)
			{
				shaderentity.layerMask = layer->layerMask;
			}

			shaderentity.SetType(ENTITY_TYPE_DIRECTIONALLIGHT);
			shaderentity.position = light.position;
			shaderentity.SetRange(light.GetRange());
			shaderentity.SetRadius(light.radius);
			shaderentity.SetLength(light.length);
			shaderentity.SetDirection(light.direction);
			shaderentity.SetColor(float4(light.color.x * light.intensity, light.color.y * light.intensity, light.color.z * light.intensity, 1));

			const bool shadowmap = IsShadowsEnabled() && light.IsCastingShadow() && !light.IsStatic();
			const wi::rectpacker::Rect& shadow_rect = vis.visibleLightShadowRects[lightIndex];

			if (shadowmap)
			{
				shaderentity.shadowAtlasMulAdd.x = shadow_rect.w * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.y = shadow_rect.h * atlas_dim_rcp.y;
				shaderentity.shadowAtlasMulAdd.z = shadow_rect.x * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.w = shadow_rect.y * atlas_dim_rcp.y;
			}

			shaderentity.SetIndices(matrixCounter, 0);

			const uint cascade_count = std::min(uint(light.cascade_distances.size() + vis.scene->character_dedicated_shadows.size()), MATRIXARRAY_COUNT - matrixCounter);
			shaderentity.SetShadowCascadeCount(cascade_count);

			if (shadowmap && cascade_count > 0)
			{
				SHCAM* shcams = (SHCAM*)alloca(sizeof(SHCAM) * cascade_count);
				CreateDirLightShadowCams(light, *vis.camera, shcams, cascade_count, shadow_rect, vis.scene->character_dedicated_shadows.data(), vis.scene->character_dedicated_shadows.size());

				//GGMAX delayed shadow cascades: decide per-cascade refresh and freeze
				//the matrices of skipped cascades so shaders sample them with the
				//exact view-projection they were last rendered with. Only the first
				//shadow-casting directional light gets the treatment (GG has one sun).
				//GGMAX 1.59: dedicated character slots no longer disable the feature —
				//the stagger group is OFFSET past them (dedicated slots + sun cascade 0
				//refresh every frame; sun cascades 1..N stagger), and a count change
				//forces a full refresh so frozen matrices never cross cascades.
				const uint32_t gg_dedicated_count = (uint32_t)vis.scene->character_dedicated_shadows.size();
				const bool ggDelayed = delayedShadowCascadesEnabled
					&& cascade_count <= DelayedShadowCascadeState::MAX_CASCADES
					&& cascade_count > gg_dedicated_count
					&& delayedShadowState.decisionFrame != device->GetFrameCount();
				if (!ggDelayed) // GGMAX 3.165 instrument
				{
					if (!delayedShadowCascadesEnabled) gg_ds_nodecide_reason[0].fetch_add(1);
					else if (cascade_count > DelayedShadowCascadeState::MAX_CASCADES) gg_ds_nodecide_reason[1].fetch_add(1);
					else if (cascade_count <= gg_dedicated_count) gg_ds_nodecide_reason[2].fetch_add(1);
					else gg_ds_nodecide_reason[3].fetch_add(1);
				}
				if (ggDelayed)
				{
					DelayedShadowCascadeState& st = delayedShadowState;
					const uint64_t fc = device->GetFrameCount();
					st.decisionFrame = fc;
					st.seq++; // GGMAX BR-0048 follow-up: the stagger's own clock (one tick per decision)
					// GGMAX BR-0048 follow-up: a terrain chunk's drawn DETAIL mesh changed this frame (wiTerrain.cpp) - it cannot
					// be held back like a LOD step (a retired detail mesh is deleted), so the far cascades refresh with it.
					const bool ggTerrainChanged = gg_terrain_caster_change.exchange(0) != 0;
					const wi::ecs::Entity lightEnt = vis.scene->lights.GetEntity(lightIndex);

					const bool gg_fr[6] = { !st.valid, st.lightEntity != lightEnt, st.dedicatedCount != gg_dedicated_count,
						st.rectX != shadow_rect.x || st.rectY != shadow_rect.y || st.rectW != shadow_rect.w || st.rectH != shadow_rect.h,
						st.atlasWidth != shadowMapAtlas.desc.width || st.atlasHeight != shadowMapAtlas.desc.height,
						localShadowCachingEnabled && localAtlasFullClear };   // GGMAX 3.165 instrument: the forceAll terms one by one
					gg_ds_decided.fetch_add(1);
					for (int r = 0; r < 6; ++r) if (gg_fr[r]) gg_ds_force_reason[r].fetch_add(1);
					if (gg_fr[3])
					{
						gg_ds_rect_changes.fetch_add(1);
						gg_ds_last_rect[0].store(shadow_rect.x); gg_ds_last_rect[1].store(shadow_rect.y);
						gg_ds_last_rect[2].store(shadow_rect.w); gg_ds_last_rect[3].store(shadow_rect.h);
					}
					const bool forceAll = !st.valid
						|| st.lightEntity != lightEnt
						|| st.dedicatedCount != gg_dedicated_count // 1.59: slot indices shifted — frozen matrices unusable
						|| st.rectX != shadow_rect.x || st.rectY != shadow_rect.y
						|| st.rectW != shadow_rect.w || st.rectH != shadow_rect.h
						|| st.atlasWidth != shadowMapAtlas.desc.width
						|| st.atlasHeight != shadowMapAtlas.desc.height
						|| (localShadowCachingEnabled && localAtlasFullClear); // Phase 2: a local full-clear also re-renders the sun consistently
					if (forceAll) gg_ds_forceall.fetch_add(1);
					st.fullClearThisFrame = forceAll;

					for (uint32_t c = 0; c < cascade_count; ++c) st.update[c] = true;
					if (!forceAll)
					{
						// Cascade-blend SYNC (fixes the "two terrain shapes" cliff-shadow flicker under
						// delayed shadows). The lighting shader deterministically BLENDS adjacent cascades
						// in the edge-fade band, so the two cascades a boundary pixel lerps between must
						// hold the SAME-age snapshot — otherwise the blend oscillates between their
						// silhouettes (which differ by terrain LOD floor and, during VT re-stream, by the
						// per-frame IsGenerating/IsVisible chunk set) even at a static camera. The old
						// per-cascade /2 /3 /4 /9 cadence + load-leveling deliberately DESYNCED cascades
						// 1/2/3 — exactly what produced the flicker. Instead: cascade 0 every frame, and
						// cascades 1..N TOGETHER every `interval`th frame, so every far-cascade boundary is
						// always self-consistent while still ~halving (interval 2) or ~quartering (interval
						// 4 = "Laptop") the staggered cascades' cost. Cascades 1..N always move as one group,
						// so raising the interval never re-introduces the cross-cascade desync flicker.
						const int interval = delayedShadowCascadeInterval < 2 ? 2 : delayedShadowCascadeInterval;
						if ((st.seq % (uint64_t)interval) != 0) // GGMAX BR-0048 follow-up: st.seq, was (int)fc
						{
							if (ggTerrainChanged && gg_terrain_lod_hold)
							{
								gg_ds_terrain_refresh.fetch_add(1); // the whole far group refreshes (keeps the cascade-blend sync)
							}
							else
							{
								// 1.59: dedicated slots (0..N-1, animated characters) and sun cascade 0
								// (slot N) refresh every frame; only sun cascades 1.. stagger.
								for (uint32_t c = gg_dedicated_count + 1; c < cascade_count; ++c) st.update[c] = false;
							}
						}
						//camera translation override (64 world units, DX11): a real move
						//refreshes stale cascades immediately
						XMFLOAT3 eye;
						XMStoreFloat3(&eye, vis.camera->GetEye());
						for (uint32_t c = 0; c < cascade_count; ++c)
						{
							if (st.update[c]) continue;
							const float dx = eye.x - st.cachedEye[c].x;
							const float dy = eye.y - st.cachedEye[c].y;
							const float dz = eye.z - st.cachedEye[c].z;
							if (dx * dx + dy * dy + dz * dz > 64.0f * 64.0f) st.update[c] = true;
						}
					}

					// GGMAX BR-0048 follow-up instrument (on once the harness reads DELAYED_SHADOW_STATS): on a decision that does
					// NOT refresh the far group, count shadow-casting terrain chunks inside a far cascade whose drawn LOD differs from
					// the LOD the far cascades last cast them with = the one-frame blotch Lee saw. Refresh decisions record the LOD.
					if (gg_ds_terrain_instrument && cascade_count > gg_dedicated_count + 1)
					{
						const uint32_t ggC1 = gg_dedicated_count + 1;
						const bool ggFarRefresh = st.update[ggC1];
						const Scene& ggSc = *vis.scene;
						if (ggFarRefresh) gg_ds_far_lod.clear(); else gg_ds_skip_frames.fetch_add(1);
						uint32_t ggStale = 0;
						const size_t ggN = std::min(ggSc.objects.GetCount(), ggSc.aabb_objects.size());
						for (size_t i = 0; i < ggN; ++i)
						{
							const ObjectComponent& o = ggSc.objects[i];
							if (!(o.GetFilterMask() & FILTER_TERRAIN) || !o.IsCastingShadow())
								continue;
							bool ggInFar = false;
							for (uint32_t c = ggC1; c < cascade_count && !ggInFar; ++c)
								ggInFar = shcams[c].frustum.CheckBoxFast(ggSc.aabb_objects[i]);
							if (!ggInFar)
								continue;
							const wi::ecs::Entity e = ggSc.objects.GetEntity(i);
							if (ggFarRefresh)
								gg_ds_far_lod[e] = o.lod;
							else
							{
								auto it = gg_ds_far_lod.find(e);
								if (it != gg_ds_far_lod.end() && it->second != o.lod)
									ggStale++;
							}
						}
						if (ggStale > 0) { gg_ds_stale_frames.fetch_add(1); gg_ds_stale_chunks.fetch_add(ggStale); }
					}

					XMFLOAT3 eyeNow;
					XMStoreFloat3(&eyeNow, vis.camera->GetEye());
					for (uint32_t c = 0; c < cascade_count; ++c)
					{
						if (st.update[c])
						{
							XMStoreFloat4x4(&st.cachedVP[c], shcams[c].view_projection);
							st.cachedEye[c] = eyeNow;
						}
						matrixArray[matrixCounter++] = st.cachedVP[c];
					}
					st.lightEntity = lightEnt;
					st.dedicatedCount = gg_dedicated_count; // 1.59
					st.rectX = shadow_rect.x; st.rectY = shadow_rect.y;
					st.rectW = shadow_rect.w; st.rectH = shadow_rect.h;
					st.atlasWidth = shadowMapAtlas.desc.width;
					st.atlasHeight = shadowMapAtlas.desc.height;
					st.valid = true;
					st.active = true;
				}
				else
				{
					for (size_t cascade = 0; cascade < cascade_count; ++cascade)
					{
						XMStoreFloat4x4(&matrixArray[matrixCounter++], shcams[cascade].view_projection);
					}
				}
			}

			if (light.IsCastingShadow() && (!GG_LocalShadowBudgetActive() || shadow_rect.w > 0))
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_CASTING_SHADOW);
			}
			if (light.IsStatic())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_STATIC);
			}

			if (light.IsVolumetricCloudsEnabled())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_VOLUMETRICCLOUDS);
			}

			gg_record_light_slot(lightIndex);
			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			lightarray_count_directional++;
		}

		// Write spot lights into entity array:
		lightarray_offset_spot = entityCounter;
		for (uint32_t lightIndex : vis.visibleLights)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}

			const LightComponent& light = vis.scene->lights[lightIndex];
			if (light.GetType() != LightComponent::SPOT || light.IsInactive())
				continue;

			ShaderEntity shaderentity = {};
			shaderentity.layerMask = ~0u;

			Entity entity = vis.scene->lights.GetEntity(lightIndex);
			const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
			if (layer != nullptr)
			{
				shaderentity.layerMask = layer->layerMask;
			}

			shaderentity.SetType(ENTITY_TYPE_SPOTLIGHT);
			shaderentity.position = light.position;
			shaderentity.SetRange(light.GetRange());
			shaderentity.SetRadius(light.radius);
			shaderentity.SetLength(light.length);
			shaderentity.SetDirection(light.direction);
			shaderentity.SetColor(float4(light.color.x * light.intensity, light.color.y * light.intensity, light.color.z * light.intensity, 1));

			const bool shadowmap = IsShadowsEnabled() && light.IsCastingShadow() && !light.IsStatic();
			const wi::rectpacker::Rect& shadow_rect = vis.visibleLightShadowRects[lightIndex];

			const uint maskTex = light.maskTexDescriptor < 0 ? 0 : light.maskTexDescriptor;

			if (shadowmap)
			{
				shaderentity.shadowAtlasMulAdd.x = shadow_rect.w * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.y = shadow_rect.h * atlas_dim_rcp.y;
				shaderentity.shadowAtlasMulAdd.z = shadow_rect.x * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.w = shadow_rect.y * atlas_dim_rcp.y;
			}

			// GGMAX 2026-12-09: bound the slot +0 write like the decal / probe loops (a rim spot takes 6 slots, so the 256-slot
			// FrameCB matrixArray can now fill with far fewer lights). No slot = no shadow and no mask this frame.
			const bool gg_noMatrix = (shadowmap || maskTex > 0) && matrixCounter >= MATRIXARRAY_COUNT;
			shaderentity.SetIndices(gg_noMatrix ? 0 : matrixCounter, gg_noMatrix ? 0 : maskTex);

			const float outerConeAngle = light.outerConeAngle;
			const float innerConeAngle = std::min(light.innerConeAngle, outerConeAngle);
			const float outerConeAngleCos = std::cos(outerConeAngle);
			const float innerConeAngleCos = std::cos(innerConeAngle);

			// https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_lights_punctual#inner-and-outer-cone-angles
			const float lightAngleScale = 1.0f / std::max(0.001f, innerConeAngleCos - outerConeAngleCos);
			const float lightAngleOffset = -outerConeAngleCos * lightAngleScale;

			shaderentity.SetConeAngleCos(outerConeAngleCos);
			shaderentity.SetAngleScale(lightAngleScale);
			shaderentity.SetAngleOffset(lightAngleOffset);

			if (!gg_noMatrix && (shadowmap || (maskTex > 0)))
			{
				SHCAM shcam;
				CreateSpotLightShadowCam(light, shcam);
				XMStoreFloat4x4(&matrixArray[matrixCounter++], shcam.view_projection);
			}

			// GGMAX 2026-12-09 RIM (gg_spot_rim_shadow_deg): a rim strip's receiver reads the five rim matrices from slots +1..+5.
			// Slot +0 stays the full-cone matrix (light masks project through it). The strip shape is the latch (gg_SpotRimRect).
			// No room for all five = draw the light unshadowed this frame (never sample the strip through the single-map path).
			bool gg_rimNoRoom = gg_noMatrix;
			if (shadowmap && !gg_noMatrix && gg_SpotRimRect(light, shadow_rect))
			{
				if (matrixCounter + 5 <= MATRIXARRAY_COUNT)
				{
					SHCAM gg_rim[5];
					CreateSpotRimShadowCams(light, gg_rim);
					for (int gg_t = 0; gg_t < 5; ++gg_t)
						XMStoreFloat4x4(&matrixArray[matrixCounter++], gg_rim[gg_t].view_projection);
					shaderentity.SetFlags(ENTITY_FLAG_LIGHT_SPOT_RIMSHADOW);
				}
				else
				{
					gg_rimNoRoom = true;
				}
			}

			if (light.IsCastingShadow() && (!GG_LocalShadowBudgetActive() || shadow_rect.w > 0) && !gg_rimNoRoom)
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_CASTING_SHADOW);
			}
			if (light.IsStatic())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_STATIC);
			}

			if (light.IsVolumetricCloudsEnabled())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_VOLUMETRICCLOUDS);
			}

			gg_record_light_slot(lightIndex);
			gg_record_seen_slot(entity, light);
			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			lightarray_count_spot++;
		}

		// Write point lights into entity array:
		lightarray_offset_point = entityCounter;
		for (uint32_t lightIndex : vis.visibleLights)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}

			const LightComponent& light = vis.scene->lights[lightIndex];
			if (light.GetType() != LightComponent::POINT || light.IsInactive())
				continue;

			ShaderEntity shaderentity = {};
			shaderentity.layerMask = ~0u;

			Entity entity = vis.scene->lights.GetEntity(lightIndex);
			const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
			if (layer != nullptr)
			{
				shaderentity.layerMask = layer->layerMask;
			}

			shaderentity.SetType(ENTITY_TYPE_POINTLIGHT);
			shaderentity.position = light.position;
			shaderentity.SetRange(light.GetRange());
			shaderentity.SetRadius(light.radius);
			shaderentity.SetLength(light.length);
			shaderentity.SetDirection(light.direction);
			shaderentity.SetColor(float4(light.color.x * light.intensity, light.color.y * light.intensity, light.color.z * light.intensity, 1));

			const bool shadowmap = IsShadowsEnabled() && light.IsCastingShadow() && !light.IsStatic();
			const wi::rectpacker::Rect& shadow_rect = vis.visibleLightShadowRects[lightIndex];

			const uint maskTex = light.maskTexDescriptor < 0 ? 0 : light.maskTexDescriptor;

			if (shadowmap)
			{
				shaderentity.shadowAtlasMulAdd.x = shadow_rect.w * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.y = shadow_rect.h * atlas_dim_rcp.y;
				shaderentity.shadowAtlasMulAdd.z = shadow_rect.x * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.w = shadow_rect.y * atlas_dim_rcp.y;
			}

			shaderentity.SetIndices(matrixCounter, maskTex);

			if (shadowmap)
			{
				const float FarZ = 0.1f;	// watch out: reversed depth buffer! Also, light near plane is constant for simplicity, this should match on cpu side!
				const float NearZ = std::max(1.0f, light.GetRange()); // watch out: reversed depth buffer!
				const float fRange = FarZ / (FarZ - NearZ);
				const float cubemapDepthRemapNear = fRange;
				float cubemapDepthRemapFar = -fRange * NearZ;
				if (gg_point_shadow_cushion_scale != 1.0f)
				{
					// GGMAX BR-0068: the shader divides this by (distance * 0.989); * 0.989 / k makes that distance * k instead.
					const float k = 1.0f - 0.011f * std::min(std::max(gg_point_shadow_cushion_scale, 0.0f), 8.0f);
					cubemapDepthRemapFar *= 0.989f / k;
				}
				shaderentity.SetCubeRemapNear(cubemapDepthRemapNear);
				shaderentity.SetCubeRemapFar(cubemapDepthRemapFar);
			}

			if (light.IsCastingShadow() && (!GG_LocalShadowBudgetActive() || shadow_rect.w > 0))
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_CASTING_SHADOW);
			}
			if (light.IsStatic())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_STATIC);
			}

			if (light.IsVolumetricCloudsEnabled())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_VOLUMETRICCLOUDS);
			}

			gg_record_light_slot(lightIndex);
			gg_record_seen_slot(entity, light);
			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			lightarray_count_point++;
		}

		// Write rect lights into entity array:
		lightarray_offset_rect = entityCounter;
		for (uint32_t lightIndex : vis.visibleLights)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}

			const LightComponent& light = vis.scene->lights[lightIndex];
			if (light.GetType() != LightComponent::RECTANGLE || light.IsInactive())
				continue;

			ShaderEntity shaderentity = {};
			shaderentity.layerMask = ~0u;

			Entity entity = vis.scene->lights.GetEntity(lightIndex);
			const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
			if (layer != nullptr)
			{
				shaderentity.layerMask = layer->layerMask;
			}

			shaderentity.SetType(ENTITY_TYPE_RECTLIGHT);
			shaderentity.position = light.position;
			shaderentity.SetRange(light.GetRange());
			shaderentity.SetLength(light.length);
			shaderentity.SetHeight(light.height);
			shaderentity.SetQuaternion(light.rotation);
			shaderentity.SetColor(float4(light.color.x * light.intensity, light.color.y * light.intensity, light.color.z * light.intensity, 1));

			const bool shadowmap = IsShadowsEnabled() && light.IsCastingShadow() && !light.IsStatic();
			const wi::rectpacker::Rect& shadow_rect = vis.visibleLightShadowRects[lightIndex];

			const uint maskTex = light.maskTexDescriptor < 0 ? 0 : light.maskTexDescriptor;

			if (shadowmap)
			{
				shaderentity.shadowAtlasMulAdd.x = shadow_rect.w * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.y = shadow_rect.h * atlas_dim_rcp.y;
				shaderentity.shadowAtlasMulAdd.z = shadow_rect.x * atlas_dim_rcp.x;
				shaderentity.shadowAtlasMulAdd.w = shadow_rect.y * atlas_dim_rcp.y;
			}

			const bool gg_noMatrix = (shadowmap || maskTex > 0) && matrixCounter >= MATRIXARRAY_COUNT; // GGMAX 2026-12-09: bounded like the spot
			shaderentity.SetIndices(gg_noMatrix ? 0 : matrixCounter, gg_noMatrix ? 0 : maskTex);

			if (!gg_noMatrix && (shadowmap || (maskTex > 0)))
			{
				SHCAM shcam;
				CreateSpotLightShadowCam(light, shcam);
				XMStoreFloat4x4(&matrixArray[matrixCounter++], shcam.view_projection);
			}

			if (light.IsCastingShadow() && (!GG_LocalShadowBudgetActive() || shadow_rect.w > 0) && !gg_noMatrix)
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_CASTING_SHADOW);
			}
			if (light.IsStatic())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_STATIC);
			}

			if (light.IsVolumetricCloudsEnabled())
			{
				shaderentity.SetFlags(ENTITY_FLAG_LIGHT_VOLUMETRICCLOUDS);
			}

			gg_record_light_slot(lightIndex);
			gg_record_seen_slot(entity, light);
			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			lightarray_count_rect++;
		}
		gg_fwd_slot_count = entityCounter - lightarray_offset;
		gg_fwd_slot_scene = vis.scene;

		lightarray_count = lightarray_count_directional + lightarray_count_spot + lightarray_count_point + lightarray_count_rect;
		frameCB.entity_culling_count = lightarray_count + decalarray_count + envprobearray_count;

		// Write colliders into entity array:
		forcefieldarray_offset = entityCounter;
		for (size_t i = 0; i < vis.visibleColliders.size(); ++i)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}
			ShaderEntity shaderentity = {};

			const ColliderComponent& collider = vis.visibleColliders[i];
			shaderentity.layerMask = collider.layerMask;

			if (collider.IsCapsuleShadowEnabled())
			{
				shaderentity.SetFlags(ENTITY_FLAG_CAPSULE_SHADOW_COLLIDER);
			}

			switch (collider.shape)
			{
			case ColliderComponent::Shape::Sphere:
				shaderentity.SetType(ENTITY_TYPE_COLLIDER_SPHERE);
				shaderentity.position = collider.sphere.center;
				shaderentity.SetRange(collider.sphere.radius);
				break;
			case ColliderComponent::Shape::Capsule:
				shaderentity.SetType(ENTITY_TYPE_COLLIDER_CAPSULE);
				shaderentity.position = collider.capsule.base;
				shaderentity.SetColliderTip(collider.capsule.tip);
				shaderentity.SetRange(collider.capsule.radius);
				break;
			case ColliderComponent::Shape::Plane:
				shaderentity.SetType(ENTITY_TYPE_COLLIDER_PLANE);
				shaderentity.position = collider.plane.origin;
				shaderentity.SetDirection(collider.plane.normal);
				if (matrixCounter >= MATRIXARRAY_COUNT) // GGMAX 2026-12-09: bounded like decals / probes / lights
					continue;
				shaderentity.SetIndices(matrixCounter, 0);
				matrixArray[matrixCounter++] = collider.plane.projection;
				break;
			default:
				assert(0);
				break;
			}

			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			forcefieldarray_count++;
		}

		// Write force fields into entity array:
		for (size_t i = 0; i < vis.scene->forces.GetCount(); ++i)
		{
			if (entityCounter == SHADER_ENTITY_COUNT)
			{
				entityCounter--;
				break;
			}
			ShaderEntity shaderentity = {};

			const ForceFieldComponent& force = vis.scene->forces[i];

			shaderentity.layerMask = ~0u;

			Entity entity = vis.scene->forces.GetEntity(i);
			const LayerComponent* layer = vis.scene->layers.GetComponent(entity);
			if (layer != nullptr)
			{
				shaderentity.layerMask = layer->layerMask;
			}

			switch (force.type)
			{
			default:
			case ForceFieldComponent::Type::Point:
				shaderentity.SetType(ENTITY_TYPE_FORCEFIELD_POINT);
				break;
			case ForceFieldComponent::Type::Plane:
				shaderentity.SetType(ENTITY_TYPE_FORCEFIELD_PLANE);
				break;
			}
			shaderentity.position = force.position;
			shaderentity.SetGravity(force.gravity);
			shaderentity.SetRange(std::max(0.001f, force.GetRange()));
			// The default planar force field is facing upwards, and thus the pull direction is downwards:
			shaderentity.SetDirection(force.direction);

			std::memcpy(entityArray + entityCounter, &shaderentity, sizeof(ShaderEntity));
			entityCounter++;
			forcefieldarray_count++;
		}
	}

	frameCB.probes = ShaderEntityIterator(envprobearray_offset, envprobearray_count);
	frameCB.directional_lights = ShaderEntityIterator(lightarray_offset_directional, lightarray_count_directional);
	frameCB.spotlights = ShaderEntityIterator(lightarray_offset_spot, lightarray_count_spot);
	frameCB.pointlights = ShaderEntityIterator(lightarray_offset_point, lightarray_count_point);
	frameCB.rectlights = ShaderEntityIterator(lightarray_offset_rect, lightarray_count_rect);
	frameCB.lights = ShaderEntityIterator(lightarray_offset, lightarray_count);
	frameCB.decals = ShaderEntityIterator(decalarray_offset, decalarray_count);
	frameCB.forces = ShaderEntityIterator(forcefieldarray_offset, forcefieldarray_count);
}
// GGMAX 3.185: copies the blocks of delta.cpu that differ from what the GPU buffer holds (see Scene::GGDeltaUpload). One block in 64 is
// sent anyway each frame, so a copy that was recorded but never ran on the GPU heals within a second.
bool gg_delta_upload = true;
std::atomic<uint64_t> gg_dbg_delta_bytes{ 0 }, gg_dbg_delta_total{ 0 };
static void GG_DeltaUpload(Scene::GGDeltaUpload& delta, const GPUBuffer& target, const GPUBuffer& upload, size_t size, CommandList cmd)
{
	constexpr size_t block = 4096;
	if (upload.mapped_data == nullptr || delta.cpu.size() < size || size == 0)
		return;
	const void* id = target.internal_state.get();
	const bool all = !gg_delta_upload || delta.target != id;
	delta.target = id;
	const size_t held = delta.sent.size();
	if (held < size)
		delta.sent.resize(delta.cpu.size());
	delta.refresh++;
	size_t run = 0, run_end = 0; // [run, run_end) waits to be copied
	auto flush = [&]() {
		if (run_end > run)
		{
			std::memcpy((uint8_t*)upload.mapped_data + run, delta.cpu.data() + run, run_end - run);
			device->CopyBuffer(&target, run, &upload, run, run_end - run, cmd);
			gg_dbg_delta_bytes.fetch_add(run_end - run, std::memory_order_relaxed);
		}
	};
	uint32_t index = 0;
	for (size_t o = 0; o < size; o += block, ++index)
	{
		const size_t n = std::min(block, size - o);
		const bool changed = all || o + n > held || ((index + delta.refresh) & 63u) == 0
			|| std::memcmp(delta.cpu.data() + o, delta.sent.data() + o, n) != 0;
		if (!changed)
			continue;
		std::memcpy(delta.sent.data() + o, delta.cpu.data() + o, n);
		if (o != run_end)
		{
			flush();
			run = o;
		}
		run_end = o + n;
	}
	flush();
	gg_dbg_delta_total.fetch_add(size, std::memory_order_relaxed);
}

void UpdateRenderData(
	const Visibility& vis,
	const FrameCB& frameCB,
	CommandList cmd
)
{
	device->EventBegin("UpdateRenderData", cmd);

	auto prof_updatebuffer_cpu = wi::profiler::BeginRangeCPU("Update Buffers (CPU)");
	auto prof_updatebuffer_gpu = wi::profiler::BeginRangeGPU("Update Buffers (GPU)", cmd);

	PushBarrier(GPUBarrier::Image(&textures[TEXTYPE_3D_WIND], textures[TEXTYPE_3D_WIND].desc.layout, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&textures[TEXTYPE_3D_WIND_PREV], textures[TEXTYPE_3D_WIND_PREV].desc.layout, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&textures[TEXTYPE_2D_CAUSTICS], textures[TEXTYPE_2D_CAUSTICS].desc.layout, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Buffer(&buffers[BUFFERTYPE_INDIRECT_DEBUG_0], ResourceState::VERTEX_BUFFER | ResourceState::INDIRECT_ARGUMENT, ResourceState::COPY_SRC));
	FlushBarriers(cmd);

	device->ClearUAV(&textures[TEXTYPE_3D_WIND], 0, cmd);
	device->ClearUAV(&textures[TEXTYPE_3D_WIND_PREV], 0, cmd);
	device->ClearUAV(&textures[TEXTYPE_2D_CAUSTICS], 0, cmd);
	PushBarrier(GPUBarrier::Memory());

	device->CopyBuffer(&indirectDebugStatsReadback[device->GetBufferIndex()], 0, &buffers[BUFFERTYPE_INDIRECT_DEBUG_0], 0, sizeof(IndirectDrawArgsInstanced), cmd);
	indirectDebugStatsReadback_available[device->GetBufferIndex()] = true;
	PushBarrier(GPUBarrier::Buffer(&buffers[BUFFERTYPE_INDIRECT_DEBUG_0], ResourceState::COPY_SRC, ResourceState::COPY_DST));

	PushBarrier(GPUBarrier::Buffer(&vis.scene->meshletBuffer, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS));

	PushBarrier(GPUBarrier::Buffer(&buffers[BUFFERTYPE_FRAMECB], ResourceState::CONSTANT_BUFFER, ResourceState::COPY_DST));
	if (vis.scene->instanceBuffer.IsValid())
	{
		PushBarrier(GPUBarrier::Buffer(&vis.scene->instanceBuffer, ResourceState::SHADER_RESOURCE, ResourceState::COPY_DST));
	}
	if (vis.scene->geometryBuffer.IsValid())
	{
		PushBarrier(GPUBarrier::Buffer(&vis.scene->geometryBuffer, ResourceState::SHADER_RESOURCE, ResourceState::COPY_DST));
	}
	if (vis.scene->materialBuffer.IsValid())
	{
		PushBarrier(GPUBarrier::Buffer(&vis.scene->materialBuffer, ResourceState::SHADER_RESOURCE, ResourceState::COPY_DST));
	}
	if (vis.scene->skinningBuffer.IsValid())
	{
		PushBarrier(GPUBarrier::Buffer(&vis.scene->skinningBuffer, ResourceState::SHADER_RESOURCE, ResourceState::COPY_DST));
	}
	FlushBarriers(cmd);

	device->UpdateBuffer(&buffers[BUFFERTYPE_FRAMECB], &frameCB, cmd);
	PushBarrier(GPUBarrier::Buffer(&buffers[BUFFERTYPE_FRAMECB], ResourceState::COPY_DST, ResourceState::CONSTANT_BUFFER));

	if (vis.scene->instanceBuffer.IsValid() && vis.scene->instanceArraySize > 0)
	{
		GG_DeltaUpload(vis.scene->gg_delta_instances, vis.scene->instanceBuffer, vis.scene->instanceUploadBuffer[vis.scene->cpu_gpu_mapped_resource_index],
			vis.scene->instanceArraySize * sizeof(ShaderMeshInstance), cmd); // GGMAX 3.185
		PushBarrier(GPUBarrier::Buffer(&vis.scene->instanceBuffer, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE));
	}

	if (vis.scene->geometryBuffer.IsValid() && vis.scene->geometryArraySize > 0)
	{
		GG_DeltaUpload(vis.scene->gg_delta_geometries, vis.scene->geometryBuffer, vis.scene->geometryUploadBuffer[vis.scene->cpu_gpu_mapped_resource_index],
			vis.scene->geometryArraySize * sizeof(ShaderGeometry), cmd); // GGMAX 3.185
		PushBarrier(GPUBarrier::Buffer(&vis.scene->geometryBuffer, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE));
	}

	if (vis.scene->materialBuffer.IsValid() && vis.scene->materialArraySize > 0)
	{
		GG_DeltaUpload(vis.scene->gg_delta_materials, vis.scene->materialBuffer, vis.scene->materialUploadBuffer[vis.scene->cpu_gpu_mapped_resource_index],
			vis.scene->materialArraySize * sizeof(ShaderMaterial), cmd); // GGMAX 3.185
		PushBarrier(GPUBarrier::Buffer(&vis.scene->materialBuffer, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE));
	}

	if (vis.scene->skinningBuffer.IsValid() && vis.scene->skinningDataSize > 0)
	{
		device->CopyBuffer(
			&vis.scene->skinningBuffer,
			0,
			&vis.scene->skinningUploadBuffer[vis.scene->cpu_gpu_mapped_resource_index],
			0,
			vis.scene->skinningDataSize,
			cmd
		);
		PushBarrier(GPUBarrier::Buffer(&vis.scene->skinningBuffer, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE));
	}

	if (vis.scene->voxelgrid_gpu.IsValid() && vis.scene->voxel_grids.GetCount() > 0)
	{
		VoxelGrid& voxelgrid = vis.scene->voxel_grids[0];
		device->UpdateBuffer(&vis.scene->voxelgrid_gpu, voxelgrid.voxels.data(), cmd, voxelgrid.voxels.size() * sizeof(uint64_t));
		PushBarrier(GPUBarrier::Buffer(&vis.scene->voxelgrid_gpu, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE));
	}

	// Indirect debug buffer - clear indirect args:
	IndirectDrawArgsInstanced debug_indirect = {};
	debug_indirect.VertexCountPerInstance = 0;
	debug_indirect.InstanceCount = 1;
	debug_indirect.StartVertexLocation = 0;
	debug_indirect.StartInstanceLocation = 0;
	device->UpdateBuffer(&buffers[BUFFERTYPE_INDIRECT_DEBUG_0], &debug_indirect, cmd, sizeof(debug_indirect));
	PushBarrier(GPUBarrier::Buffer(&buffers[BUFFERTYPE_INDIRECT_DEBUG_0], ResourceState::COPY_DST, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Buffer(&buffers[BUFFERTYPE_INDIRECT_DEBUG_1], ResourceState::UNORDERED_ACCESS, ResourceState::VERTEX_BUFFER | ResourceState::INDIRECT_ARGUMENT));

	// Flush buffer updates:
	FlushBarriers(cmd);

	wi::profiler::EndRange(prof_updatebuffer_cpu);
	wi::profiler::EndRange(prof_updatebuffer_gpu);

	BindCommonResources(cmd);

	{
		auto range = wi::profiler::BeginRangeGPU("Wind", cmd);
		device->EventBegin("Wind", cmd);
		if (
			vis.scene->weather.windDirection.x != 0 ||
			vis.scene->weather.windDirection.y != 0 ||
			vis.scene->weather.windDirection.z != 0
			)
		{
			device->BindComputeShader(&shaders[CSTYPE_WIND], cmd);
			device->BindUAV(&textures[TEXTYPE_3D_WIND], 0, cmd);
			device->BindUAV(&textures[TEXTYPE_3D_WIND_PREV], 1, cmd);
			const TextureDesc& desc = textures[TEXTYPE_3D_WIND].GetDesc();
			device->Dispatch(desc.width / 8, desc.height / 8, desc.depth / 8, cmd);
		}
		PushBarrier(GPUBarrier::Image(&textures[TEXTYPE_3D_WIND], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_3D_WIND].desc.layout));
		PushBarrier(GPUBarrier::Image(&textures[TEXTYPE_3D_WIND_PREV], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_3D_WIND_PREV].desc.layout));
		device->EventEnd(cmd);
		wi::profiler::EndRange(range);
	}
	{
		auto range = wi::profiler::BeginRangeGPU("Caustics", cmd);
		device->EventBegin("Caustics", cmd);
		device->BindComputeShader(&shaders[CSTYPE_CAUSTICS], cmd);
		device->BindUAV(&textures[TEXTYPE_2D_CAUSTICS], 0, cmd);
		const TextureDesc& desc = textures[TEXTYPE_2D_CAUSTICS].GetDesc();
		device->Dispatch(desc.width / 8, desc.height / 8, 1, cmd);
		PushBarrier(GPUBarrier::Image(&textures[TEXTYPE_2D_CAUSTICS], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_2D_CAUSTICS].desc.layout));
		device->EventEnd(cmd);
		wi::profiler::EndRange(range);
	}

	{
		device->EventBegin("Skinning and Morph", cmd);
		auto range = wi::profiler::BeginRangeGPU("Skinning and Morph", cmd);
		int descriptor_skinningbuffer = -1;
		if (vis.scene->skinningBuffer.IsValid())
		{
			descriptor_skinningbuffer = device->GetDescriptorIndex(&vis.scene->skinningBuffer, SubresourceType::SRV);
		}
		else if (vis.scene->skinningUploadBuffer[vis.scene->cpu_gpu_mapped_resource_index].IsValid())
		{
			// In this case we use the upload buffer directly, this will be the case with UMA GPU:
			descriptor_skinningbuffer = device->GetDescriptorIndex(&vis.scene->skinningUploadBuffer[vis.scene->cpu_gpu_mapped_resource_index], SubresourceType::SRV);
		}
		device->BindComputeShader(&shaders[CSTYPE_SKINNING], cmd);

		// GGMAX 3.25 - REDUCTION SCALE, the GPU half.
		//
		// Stock, this loop dispatches skinning for every skinned mesh in the SCENE - not the
		// visible set, the scene - every frame, whatever the distance and whether or not the
		// pose changed. On a level with a lot of characters that is the whole of the 3-6 ms Lee
		// measured on his AMD card while only his own weapon was animating nearby.
		//
		// When an object's animation was skipped this frame its bone matrices are byte-identical
		// to last frame's, so the skinning dispatch would recompute exactly the vertices already
		// sitting in the streamout buffer. Skipping the dispatch leaves that buffer alone and
		// the mesh draws from it unchanged - which is precisely the intended result, a held pose.
		//
		// Built from OBJECTS, not meshes, because distance is a property of the instance. A mesh
		// instanced by several objects is skinned if ANY of them wants it this frame; a mesh no
		// object references is left alone and dispatches as before, because there is nothing to
		// measure a distance from and a wrong guess there would freeze something visible.
		// ★ GGMAX 3.25n: read the SAME per-armature decision the animation system made this
		// frame. It is not recomputed here on purpose. The previous version derived its own answer
		// per OBJECT, and a GameGuru character is several objects sharing one armature - so the
		// head and the body skinned on different frames, from different armature states, and the
		// character grew a second head. The unit of a skinned pose is the armature.
		const bool gg_red_active = !wi::scene::gg_anim_armature_update.empty();

		for (size_t i = 0; i < vis.scene->meshes.GetCount(); ++i)
		{
			Entity entity = vis.scene->meshes.GetEntity(i);
			const MeshComponent& mesh = vis.scene->meshes[i];

			// This mesh was held this frame: its armature's bone matrices are unchanged and the
			// half being drawn already holds that pose. Meshes with no armature (morph-only) are
			// never held.
			// ★ GGMAX 3.107: read the PER-MESH decision RunMeshUpdateSystem made (and gated its
			// ping-pong swap on), not the armature vector - that decision also refuses to hold a
			// mesh whose streamout has never been written, and the swap and the dispatch must
			// agree or the drawn half goes stale (3.92).
			if (gg_red_active && mesh.gg_skin_held)
			{
				// GGMAX 3.107 instrument - what a held mesh REALLY draws this frame: a half no
				// dispatch ever wrote (garbage: the splayed character) or a written half that is not
				// the newest (an old pose: the double-swap flick). Both must stay 0 with the guard on.
				if (mesh.so_pos.IsValid())
				{
					const uint8_t gg_b = mesh.gg_so_bit(mesh.so_pos);
					if ((mesh.gg_so_written & gg_b) == 0) wi::scene::gg_skin_drawn_garbage++;
					else if (mesh.gg_so_last_bit != 0 && gg_b != mesh.gg_so_last_bit) wi::scene::gg_skin_drawn_stale++;
				}
				continue;
			}

			if (
				(mesh.IsSkinned() || !mesh.morph_targets.empty() || mesh.vb_bon.IsValid()) && // Note: even if all morphs are inactive, the skinning must be done
				mesh.streamoutBuffer.IsValid()
				)
			{
				SkinningPushConstants push;
				push.vb_pos_wind = mesh.vb_pos_wind.descriptor_srv;
				push.vb_nor = mesh.vb_nor.descriptor_srv;
				push.vb_tan = mesh.vb_tan.descriptor_srv;
				push.so_pos = mesh.so_pos.descriptor_uav;
				push.so_nor = mesh.so_nor.descriptor_uav;
				push.so_tan = mesh.so_tan.descriptor_uav;
				push.skinningbuffer_index = descriptor_skinningbuffer;
				const ArmatureComponent* armature = vis.scene->armatures.GetComponent(mesh.armatureID);
				if (armature != nullptr)
				{
					push.bone_offset = armature->gpuBoneOffset;
				}
				else
				{
					const SoftBodyPhysicsComponent* softbody = vis.scene->softbodies.GetComponent(entity);
					if (softbody != nullptr)
					{
						push.bone_offset = softbody->gpuBoneOffset;
					}
					else
					{
						push.bone_offset = ~0u;
					}
				}
				push.vb_bon = mesh.vb_bon.descriptor_srv;
				if (mesh.active_morph_count > 0)
				{
					push.morph_count = mesh.active_morph_count;
					push.morph_offset = mesh.morphGPUOffset;
					push.morphvb_index = mesh.vb_mor.descriptor_srv;
				}
				else
				{
					push.morph_count = 0;
					push.morph_offset = ~0u;
					push.morphvb_index = -1;
				}
				if (IsFormatUnorm(mesh.position_format))
				{
					push.aabb_min = mesh.aabb._min;
					push.aabb_max = mesh.aabb._max;
				}
				else
				{
					push.aabb_min = {};
					push.aabb_max = {};
				}
				push.vertexCount = (uint)mesh.vertex_positions.size();
				push.influence_div4 = mesh.GetBoneInfluenceDiv4();
				device->PushConstants(&push, sizeof(push), cmd);

				device->Dispatch(((uint32_t)mesh.vertex_positions.size() + 63) / 64, 1, 1, cmd);
				mesh.gg_so_last_bit = mesh.gg_so_bit(mesh.so_pos);   // GGMAX 3.107: this half now holds
				mesh.gg_so_written |= mesh.gg_so_last_bit;            // the newest pose

				PushBarrier(GPUBarrier::Buffer(&mesh.streamoutBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE));
			}
		}

		wi::profiler::EndRange(range); // Skinning and Morph
		device->EventEnd(cmd); // Skinning and Morph
	}

	FlushBarriers(cmd); // wind/skinning flush

	// Hair particle systems clearing (needs to be for everything, not just visible):
	HairParticleSystem::InitializeGPUBuffersIfNeeded(vis.scene->hairs.GetData(), vis.scene->hairs.GetCount(), cmd);

	// Hair particle systems GPU simulation:
	//	(This must be non-async too, as prepass will render hairs!)
	static thread_local wi::vector<HairParticleSystem::UpdateGPUItem> hair_updates;
	if (!vis.visibleHairs.empty())
	{
		// GGMAX 1.37: skip the whole hair/grass simulation when its output would be identical
		// to last frame's — camera parked (the sim's per-strand culling + camera-bend are the
		// only view inputs), no wind (the only time input GG uses), and every visible system
		// settled (>=4 sims since creation/regeneration/move — fills both position ping-pong
		// buffers; the vb_pos swap in UpdateCPU keeps running, which is safe because both
		// buffers hold identical converged data, so draws and motion vectors stay correct).
		// Saved ~1.9ms GPU on the TESTPRO1 gate view (2M strands). gg_hair_sim_static_skip=false
		// restores stock every-frame simulation.
		// GGMAX 1.37c: two-tier decision. FORCING events (feature off, camera motion, any
		// unsettled system) demand genuine full-rate and arm a cooldown; the wind cadence may
		// only engage once everything has been calm for the whole cooldown — so transition
		// windows (level-load streaming, painting) run bit-for-bit stock-smooth instead of
		// bouncing between full-rate and skipping.
		bool gg_force_fullrate = !gg_hair_sim_static_skip;
		{
			const XMFLOAT3 eye = vis.camera->Eye;
			const XMFLOAT3 at = vis.camera->At;
			if (std::memcmp(&gg_hair_prev_eye, &eye, sizeof(eye)) != 0 ||
				std::memcmp(&gg_hair_prev_at, &at, sizeof(at)) != 0)
			{
				gg_hair_prev_eye = eye;
				gg_hair_prev_at = at;
				gg_hair_parked_frames = 0;
			}
			else if (gg_hair_parked_frames < 1000000u)
			{
				gg_hair_parked_frames++;
			}
			if (gg_hair_parked_frames < 4)
				gg_force_fullrate = true;
		}

		for (uint32_t hairIndex : vis.visibleHairs)
		{
			const wi::HairParticleSystem& hair = vis.scene->hairs[hairIndex];
			const MeshComponent* mesh = vis.scene->meshes.GetComponent(hair.meshID);

			if (mesh != nullptr)
			{
				Entity entity = vis.scene->hairs.GetEntity(hairIndex);
				size_t materialIndex = vis.scene->materials.GetIndex(entity);
				if (materialIndex != INVALID_INDEX)
				{
					const MaterialComponent& material = vis.scene->materials[materialIndex];
					auto& hair_update = hair_updates.emplace_back();
					hair_update.hair = &hair;
					hair_update.instanceIndex = (uint32_t)vis.scene->objects.GetCount() + hairIndex;
					hair_update.mesh = mesh;
					hair_update.material = &material;
					if (hair.gg_sim_runs < 4)
						gg_force_fullrate = true; // GGMAX 1.37: unsettled system forces the batch
				}
			}
		}

		bool gg_sim_needed;
		if (gg_force_fullrate)
		{
			gg_hair_fullrate_cooldown = 60; // GGMAX 1.37c: ~1s of guaranteed stock full-rate
			gg_sim_needed = true;
		}
		else if (gg_hair_fullrate_cooldown > 0)
		{
			gg_hair_fullrate_cooldown--;
			gg_sim_needed = true;
		}
		else if (
			vis.scene->weather.windDirection.x != 0 ||
			vis.scene->weather.windDirection.y != 0 ||
			vis.scene->weather.windDirection.z != 0)
		{
			// Calm + windy: the sim output genuinely animates — keep it alive at a reduced,
			// perfectly REGULAR cadence (slow-motion sway) instead of freezing or full-rate.
			const uint32_t interval = std::max(1u, gg_hair_sim_wind_interval);
			gg_sim_needed = (gg_hair_parked_frames % interval) == 0;
		}
		else
		{
			gg_sim_needed = false; // calm + no wind: output cannot change — full skip
		}
		if (gg_sim_needed)
		{
			auto range = wi::profiler::BeginRangeGPU("HairParticles - Simulate", cmd);
			HairParticleSystem::UpdateGPU(hair_updates.data(), (uint32_t)hair_updates.size(), cmd);
			for (auto& hair_update : hair_updates)
			{
				hair_update.hair->gg_sim_runs++; // GGMAX 1.37
			}
			wi::profiler::EndRange(range);
		}
		else
		{
			// GGMAX 1.37d: the strands will NOT move this frame — patch each visible hair's
			// ShaderGeometry entry (still CPU-writable: the upload->GPU copy is recorded later
			// in this same command list) so vb_pre == current position buffer. Drawn velocity
			// is then exactly ZERO while frozen; on sim frames the unpatched entry carries the
			// exact one-step motion. Without this, TAA reprojected static grass from one
			// sim-step away on every skipped frame — per-frame shimmer at cadence transitions
			// (the load/paint flicker isolated by the manual knob bisect, Round E).
			if (vis.scene->geometryArrayMapped != nullptr)
			{
				// GGMAX 3.185: the geometry table was compared and copied above, so a patched entry gets its own small copy
				const bool gg_own_copy = vis.scene->geometryBuffer.IsValid() && !hair_updates.empty();
				if (gg_own_copy)
					device->Barrier(GPUBarrier::Buffer(&vis.scene->geometryBuffer, ResourceState::SHADER_RESOURCE, ResourceState::COPY_DST), cmd);
				for (auto& hair_update : hair_updates)
				{
					const HairParticleSystem& hair = *hair_update.hair;
					if (hair.gg_geometry_index != ~0u)
					{
						ShaderGeometry* gg_geometry = vis.scene->geometryArrayMapped + hair.gg_geometry_index;
						gg_geometry->vb_pre = hair.vb_pos[0].descriptor_srv;
						if (gg_own_copy)
						{
							const uint64_t gg_at = hair.gg_geometry_index * sizeof(ShaderGeometry);
							auto gg_mem = device->AllocateGPU(sizeof(ShaderGeometry), cmd);
							std::memcpy(gg_mem.data, gg_geometry, sizeof(ShaderGeometry));
							device->CopyBuffer(&vis.scene->geometryBuffer, gg_at, &gg_mem.buffer, gg_mem.offset, sizeof(ShaderGeometry), cmd);
							auto& gg_sent = vis.scene->gg_delta_geometries.sent;
							if (gg_at + sizeof(ShaderGeometry) <= gg_sent.size())
								std::memcpy(gg_sent.data() + gg_at, gg_geometry, sizeof(ShaderGeometry));
						}
					}
				}
				if (gg_own_copy)
					device->Barrier(GPUBarrier::Buffer(&vis.scene->geometryBuffer, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE), cmd);
			}
		}
		hair_updates.clear();

		// GGMAX 1.37b: tell next frame's UpdateCPU whether to advance the ping-pong —
		// the swap must track SIM frames, not wall frames (see wiHairParticle.h).
		HairParticleSystem::gg_sim_ran_last_frame = gg_sim_needed;
	}
	else
	{
		// No visible hairs -> nothing simulated; keep stock swap behavior for safety.
		HairParticleSystem::gg_sim_ran_last_frame = true;
	}

	// Impostor prepare:
	if (vis.scene->impostors.GetCount() > 0 && vis.scene->objects.GetCount() > 0 && vis.scene->impostorBuffer.IsValid())
	{
		device->EventBegin("Impostor prepare", cmd);
		auto range = wi::profiler::BeginRangeGPU("Impostor prepare", cmd);

		PushBarrier(GPUBarrier::Buffer(&vis.scene->impostorBuffer, ResourceState::SHADER_RESOURCE | ResourceState::INDIRECT_ARGUMENT, ResourceState::COPY_DST));
		FlushBarriers(cmd);
		IndirectDrawArgsIndexedInstanced clear_indirect = {};
		clear_indirect.IndexCountPerInstance = 0;
		clear_indirect.InstanceCount = 1;
		clear_indirect.StartIndexLocation = 0;
		clear_indirect.BaseVertexLocation = 0;
		clear_indirect.StartInstanceLocation = 0;
		device->UpdateBuffer(&vis.scene->impostorBuffer, &clear_indirect, cmd, sizeof(clear_indirect), vis.scene->impostor_indirect.offset);
		PushBarrier(GPUBarrier::Buffer(&vis.scene->impostorBuffer, ResourceState::COPY_DST, ResourceState::UNORDERED_ACCESS));
		FlushBarriers(cmd);

		device->BindComputeShader(&shaders[CSTYPE_IMPOSTOR_PREPARE], cmd);
		device->BindUAV(&vis.scene->impostorBuffer, 0, cmd, vis.scene->impostor_ib_format == Format::R32_UINT ? vis.scene->impostor_ib32.subresource_uav : vis.scene->impostor_ib16.subresource_uav);
		device->BindUAV(&vis.scene->impostorBuffer, 1, cmd, vis.scene->impostor_vb_pos.subresource_uav);
		device->BindUAV(&vis.scene->impostorBuffer, 2, cmd, vis.scene->impostor_vb_nor.subresource_uav);
		device->BindUAV(&vis.scene->impostorBuffer, 3, cmd, vis.scene->impostor_data.subresource_uav);
		device->BindUAV(&vis.scene->impostorBuffer, 4, cmd, vis.scene->impostor_indirect.subresource_uav);

		uint object_count = (uint)vis.scene->objects.GetCount();
		device->PushConstants(&object_count, sizeof(object_count), cmd);

		device->Dispatch((object_count + 63u) / 64u, 1, 1, cmd);

		PushBarrier(GPUBarrier::Buffer(&vis.scene->impostorBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE | ResourceState::INDIRECT_ARGUMENT));
		FlushBarriers(cmd);

		wi::profiler::EndRange(range);
		device->EventEnd(cmd);
	}
	else if(vis.scene->impostors.GetCount() > 0 && vis.scene->objects.GetCount() == 0 && vis.scene->impostorBuffer.IsValid())
	{
		device->ClearUAV(&vis.scene->impostorBuffer, 0, cmd);
		PushBarrier(GPUBarrier::Buffer(&vis.scene->impostorBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE | ResourceState::INDIRECT_ARGUMENT));
		FlushBarriers(cmd);
	}

	// Meshlets:
	if(vis.scene->instanceArraySize > 0 && vis.scene->meshletBuffer.IsValid())
	{
		device->EventBegin("Meshlet prepare", cmd);
		auto range = wi::profiler::BeginRangeGPU("Meshlet prepare", cmd);
		device->BindComputeShader(&shaders[CSTYPE_MESHLET_PREPARE], cmd);

		const GPUResource* uavs[] = {
			&vis.scene->meshletBuffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch((uint32_t)vis.scene->instanceArraySize, 1, 1, cmd);

		PushBarrier(GPUBarrier::Buffer(&vis.scene->meshletBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE));

		wi::profiler::EndRange(range);
		device->EventEnd(cmd);
	}

	FlushBarriers(cmd);

	device->EventEnd(cmd);
}


void UpdateRenderDataAsync(
	const Visibility& vis,
	const FrameCB& frameCB,
	CommandList cmd
)
{
	device->EventBegin("UpdateRenderDataAsync", cmd);

	BindCommonResources(cmd);

	for (size_t i = 0; i < vis.scene->terrains.GetCount(); ++i)
	{
		vis.scene->terrains[i].UpdateVirtualTexturesGPU(cmd);
	}

	// Wetmaps will be initialized:
	for (uint32_t objectIndex = 0; objectIndex < vis.scene->objects.GetCount(); ++objectIndex)
	{
		const ObjectComponent& object = vis.scene->objects[objectIndex];
		if (!object.wetmap.IsValid() || object.wetmap_cleared)
			continue;
		device->ClearUAV(&object.wetmap, 0, cmd);
		object.wetmap_cleared = true;
		PushBarrier(GPUBarrier::Buffer(&object.wetmap, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE));
	}
	FlushBarriers(cmd);

	// Precompute static volumetric cloud textures:
	if (!volumetric_clouds_precomputed && vis.scene->weather.IsVolumetricClouds())
	{
		// Shape Noise pass:
		{
			device->EventBegin("Shape Noise", cmd);
			device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_SHAPENOISE], cmd);

			const GPUResource* uavs[] = {
				&texture_shapeNoise,
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&texture_shapeNoise, texture_shapeNoise.desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			const int threadSize = 8;
			const int noiseThreadXY = static_cast<uint32_t>(std::ceil(texture_shapeNoise.GetDesc().width / threadSize));
			const int noiseThreadZ = static_cast<uint32_t>(std::ceil(texture_shapeNoise.GetDesc().depth / threadSize));

			device->Dispatch(noiseThreadXY, noiseThreadXY, noiseThreadZ, cmd);

			device->EventEnd(cmd);
		}

		// Detail Noise pass:
		{
			device->EventBegin("Detail Noise", cmd);
			device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_DETAILNOISE], cmd);

			const GPUResource* uavs[] = {
				&texture_detailNoise,
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&texture_detailNoise, texture_detailNoise.desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			const int threadSize = 8;
			const int noiseThreadXYZ = static_cast<uint32_t>(std::ceil(texture_detailNoise.GetDesc().width / threadSize));

			device->Dispatch(noiseThreadXYZ, noiseThreadXYZ, noiseThreadXYZ, cmd);

			device->EventEnd(cmd);
		}

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&texture_shapeNoise, ResourceState::UNORDERED_ACCESS, texture_shapeNoise.desc.layout),
				GPUBarrier::Image(&texture_detailNoise, ResourceState::UNORDERED_ACCESS, texture_detailNoise.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		// Generate mip chains for 3D textures:
		GenerateMipChain(texture_shapeNoise, MIPGENFILTER_LINEAR, cmd);
		GenerateMipChain(texture_detailNoise, MIPGENFILTER_LINEAR, cmd);

		// Curl Noise pass:
		{
			device->EventBegin("Curl Map", cmd);
			device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_CURLNOISE], cmd);

			const GPUResource* uavs[] = {
				&texture_curlNoise,
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&texture_curlNoise, texture_curlNoise.desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			const int threadSize = 16;
			const int curlRes = texture_curlNoise.GetDesc().width;
			const int curlThread = static_cast<uint32_t>(std::ceil(curlRes / threadSize));

			device->Dispatch(curlThread, curlThread, 1, cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&texture_curlNoise, ResourceState::UNORDERED_ACCESS, texture_curlNoise.desc.layout),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
		}

		// Weather Map pass:
		{
			device->EventBegin("Weather Map", cmd);
			device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_WEATHERMAP], cmd);

			const GPUResource* uavs[] = {
				&texture_weatherMap,
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&texture_weatherMap, texture_weatherMap.desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			const int threadSize = 16;
			const int weatherMapRes = texture_weatherMap.GetDesc().width;
			const int weatherThread = static_cast<uint32_t>(std::ceil(weatherMapRes / threadSize));

			device->Dispatch(weatherThread, weatherThread, 1, cmd);
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Memory(),
					GPUBarrier::Image(&texture_weatherMap, ResourceState::UNORDERED_ACCESS, texture_weatherMap.desc.layout),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
		}
		volumetric_clouds_precomputed = true;
	}

	if (vis.scene->weather.IsVolumetricClouds() && vis.scene->weather.IsVolumetricCloudsCastShadow())
	{
		const Texture* weatherMapFirst = vis.scene->weather.volumetricCloudsWeatherMapFirst.IsValid() ? &vis.scene->weather.volumetricCloudsWeatherMapFirst.GetTexture() : nullptr;
		const Texture* weatherMapSecond = vis.scene->weather.volumetricCloudsWeatherMapSecond.IsValid() ? &vis.scene->weather.volumetricCloudsWeatherMapSecond.GetTexture() : nullptr;
		ComputeVolumetricCloudShadows(cmd, weatherMapFirst, weatherMapSecond);
	}

	if (vis.scene->weather.IsRealisticSky())
	{
		wi::renderer::ComputeSkyAtmosphereTextures(cmd);
		wi::renderer::ComputeSkyAtmosphereSkyViewLut(cmd);
		if (vis.scene->weather.IsRealisticSkyAerialPerspective())
		{
			wi::renderer::ComputeSkyAtmosphereCameraVolumeLut(cmd);
		}
	}

	// GPU Particle systems simulation/sorting/culling:
	if (!vis.visibleEmitters.empty() || vis.scene->weather.rain_amount > 0)
	{
		auto range = wi::profiler::BeginRangeGPU("EmittedParticles - Simulate", cmd);
		for (uint32_t emitterIndex : vis.visibleEmitters)
		{
			const wi::EmittedParticleSystem& emitter = vis.scene->emitters[emitterIndex];
			Entity entity = vis.scene->emitters.GetEntity(emitterIndex);
			// GGMAX 2.02: removed a dead `*transforms.GetComponent(entity)` dereference here.
			// The variable was unused, and an emitter entity without a TransformComponent
			// (possible via game-side entity assembly) made it a latent null deref in the
			// per-frame simulate loop.
			const MeshComponent* mesh = vis.scene->meshes.GetComponent(emitter.meshID);
			const uint32_t instanceIndex = uint32_t(vis.scene->objects.GetCount() + vis.scene->hairs.GetCount()) + emitterIndex;

			emitter.UpdateGPU(instanceIndex, mesh, cmd);
		}
		if (vis.scene->weather.rain_amount > 0)
		{
			vis.scene->rainEmitter.UpdateGPU(vis.scene->rainInstanceOffset, nullptr, cmd);
		}
		wi::profiler::EndRange(range);
	}

	if (vis.scene->textureStreamingFeedbackBuffer.IsValid() && vis.scene->gg_feedback_write) // GGMAX 3.185: else last time's requests stand
	{
		device->ClearUAV(&vis.scene->textureStreamingFeedbackBuffer, 0, cmd);
	}

	device->EventEnd(cmd);
}

// GGMAX 1.69: feedback-chain probe — readback copies actually issued per session
std::atomic<unsigned long long> gg_dbg_stream_copies{ 0 };
void TextureStreamingReadbackCopy(
	const wi::scene::Scene& scene,
	wi::graphics::CommandList cmd
)
{
	if (scene.textureStreamingFeedbackBuffer.IsValid())
	{
		gg_dbg_stream_copies.fetch_add(1, std::memory_order_relaxed); // GGMAX 1.69
		device->Barrier(GPUBarrier::Buffer(&scene.textureStreamingFeedbackBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::COPY_SRC), cmd);
		device->CopyResource(
			&scene.textureStreamingFeedbackBuffer_readback[scene.cpu_gpu_mapped_resource_index],
			&scene.textureStreamingFeedbackBuffer,
			cmd
		);
	}
}

void UpdateOcean(
	const Visibility& vis,
	CommandList cmd
)
{
	if (!vis.scene->weather.IsOceanEnabled() || !vis.scene->ocean.IsValid())
		return;
	bool occluded = false;
	if (vis.flags & wi::renderer::Visibility::ALLOW_OCCLUSION_CULLING)
	{
		occluded = vis.scene->ocean.IsOccluded();
	}
	if (!occluded)
	{
		auto range = wi::profiler::BeginRangeGPU("Ocean - Simulate", cmd);
		wi::renderer::BindCommonResources(cmd);
		vis.scene->ocean.UpdateDisplacementMap(cmd);
		wi::profiler::EndRange(range);
	}
}
void ReadbackOcean(
	const Visibility& vis,
	CommandList cmd
)
{
	if (!vis.scene->weather.IsOceanEnabled() || !vis.scene->ocean.IsValid())
		return;
	bool occluded = false;
	if (vis.flags & wi::renderer::Visibility::ALLOW_OCCLUSION_CULLING)
	{
		occluded = vis.scene->ocean.IsOccluded();
	}
	if (!occluded)
	{
		vis.scene->ocean.CopyDisplacementMapReadback(cmd);
	}
}

void UpdateRaytracingAccelerationStructures(const Scene& scene, CommandList cmd)
{
	if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
	{
		if (!scene.TLAS.IsValid())
			return;

		device->CopyBuffer(
			&scene.TLAS.desc.top_level.instance_buffer,
			0,
			&scene.TLAS_instancesUpload[device->GetBufferIndex()],
			0,
			scene.TLAS.desc.top_level.instance_buffer.desc.size,
			cmd
		);

		// BLAS:
		{
			auto rangeCPU = wi::profiler::BeginRangeCPU("BLAS Update (CPU)");
			auto range = wi::profiler::BeginRangeGPU("BLAS Update (GPU)", cmd);
			device->EventBegin("BLAS Update", cmd);

			for (size_t i = 0; i < scene.meshes.GetCount(); ++i)
			{
				const MeshComponent& mesh = scene.meshes[i];
				for (auto& BLAS : mesh.BLASes)
				{
					if (BLAS.IsValid())
					{
						switch (mesh.BLAS_state)
						{
						default:
						case MeshComponent::BLAS_STATE_COMPLETE:
							break;
						case MeshComponent::BLAS_STATE_NEEDS_REBUILD:
							device->BuildRaytracingAccelerationStructure(&BLAS, cmd, nullptr);
							break;
						case MeshComponent::BLAS_STATE_NEEDS_REFIT:
							device->BuildRaytracingAccelerationStructure(&BLAS, cmd, &BLAS);
							break;
						}
					}
				}
				mesh.BLAS_state = MeshComponent::BLAS_STATE_COMPLETE;
			}

			for (size_t i = 0; i < scene.hairs.GetCount(); ++i)
			{
				const wi::HairParticleSystem& hair = scene.hairs[i];

				if (hair.meshID != INVALID_ENTITY && hair.BLAS.IsValid())
				{
					if (hair.must_rebuild_blas)
					{
						device->BuildRaytracingAccelerationStructure(&hair.BLAS, cmd, nullptr);
						hair.must_rebuild_blas = false;
					}
					else
					{
						device->BuildRaytracingAccelerationStructure(&hair.BLAS, cmd, &hair.BLAS);
					}
				}
			}

			for (size_t i = 0; i < scene.emitters.GetCount(); ++i)
			{
				const wi::EmittedParticleSystem& emitter = scene.emitters[i];

				if (emitter.BLAS.IsValid())
				{
					device->BuildRaytracingAccelerationStructure(&emitter.BLAS, cmd, nullptr);
				}
			}

			if (scene.weather.rain_amount > 0 && scene.rainEmitter.BLAS.IsValid())
			{
				device->BuildRaytracingAccelerationStructure(&scene.rainEmitter.BLAS, cmd, nullptr);
			}

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Buffer(&scene.TLAS.desc.top_level.instance_buffer, ResourceState::COPY_DST, ResourceState::SHADER_RESOURCE_COMPUTE),
					GPUBarrier::Memory(), // sync BLAS
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
			wi::profiler::EndRange(range);
			wi::profiler::EndRange(rangeCPU);
		}

		// TLAS:
		{
			auto rangeCPU = wi::profiler::BeginRangeCPU("TLAS Update (CPU)");
			auto range = wi::profiler::BeginRangeGPU("TLAS Update (GPU)", cmd);
			device->EventBegin("TLAS Update", cmd);

			device->BuildRaytracingAccelerationStructure(&scene.TLAS, cmd, nullptr);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Memory(&scene.TLAS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
			wi::profiler::EndRange(range);
			wi::profiler::EndRange(rangeCPU);
		}
	}
	else
	{
		BindCommonResources(cmd);
		scene.BVH.Build(scene, cmd);
	}

	scene.acceleration_structure_update_requested = false;
}


void OcclusionCulling_Reset(const Visibility& vis, CommandList cmd)
{
	if (!GetOcclusionCullingEnabled() || GetFreezeCullingCameraEnabled() || !vis.scene->queryHeap.IsValid())
	{
		return;
	}
	if (vis.visibleObjects.empty() && vis.visibleLights.empty() && !vis.scene->weather.IsOceanEnabled())
	{
		return;
	}

	const GPUQueryHeap& queryHeap = vis.scene->queryHeap;

	device->QueryReset(
		&queryHeap,
		0,
		queryHeap.desc.query_count,
		cmd
	);
}
void OcclusionCulling_Render(const CameraComponent& camera, const Visibility& vis, CommandList cmd)
{
	if (!GetOcclusionCullingEnabled() || GetFreezeCullingCameraEnabled() || !vis.scene->queryHeap.IsValid())
	{
		return;
	}
	if (vis.visibleObjects.empty() && vis.visibleLights.empty() && !vis.scene->weather.IsOceanEnabled())
	{
		return;
	}

	auto range = wi::profiler::BeginRangeGPU("Occlusion Culling Render", cmd);

	device->BindPipelineState(&PSO_occlusionquery, cmd);

	XMMATRIX VP = camera.GetViewProjection();

	const GPUQueryHeap& queryHeap = vis.scene->queryHeap;
	int query_write = vis.scene->queryheap_idx;

	if (!vis.visibleObjects.empty())
	{
		device->EventBegin("Occlusion Culling Objects", cmd);

		// GGMAX BR-0004: the camera's share of the extrusion magnitude below (the same for every object).
		const float eye_magnitude = std::max({ std::abs(camera.Eye.x), std::abs(camera.Eye.y), std::abs(camera.Eye.z) });

		for (uint32_t instanceIndex : vis.visibleObjects)
		{
			const Scene::OcclusionResult& occlusion_result = vis.scene->occlusion_results_objects[instanceIndex];

			int queryIndex = occlusion_result.occlusionQueries[query_write];
			if (queryIndex >= 0)
			{
				AABB aabb = vis.scene->aabb_objects[instanceIndex];
				// extrude the bounding box a bit:
				// GGMAX BR-0004: by an amount that grows with the distance from the origin. The box is tested
				// against a depth buffer that already holds the object itself, so a flat object (a floor tile)
				// stays visible only while the box's top face wins the depth test against its own surface.
				// Stock 0.001 is lost in float rounding away from the origin (one ulp at 135,000 = 0.0156, so
				// 135300.0f + 0.001f == 135300.0f): on a tester's floor at y = 135,300 every tile not over the
				// sky was reported occluded every frame and vanished for one frame in every (occlusion history
				// + 1). The box and the mesh are both rounded where the camera's view-projection is applied, at
				// the magnitude of the object's and the camera's coordinates, so the extrusion is 32 *
				// FLT_EPSILON of the largest of them (32-64 ulps: 0.5 units at 135,000, 0.004 at 1,000; stock
				// 0.001 below 262) - a box that much larger only makes the query more conservative.
				const float magnitude = std::max({ eye_magnitude,
					std::abs(aabb._min.x), std::abs(aabb._min.y), std::abs(aabb._min.z),
					std::abs(aabb._max.x), std::abs(aabb._max.y), std::abs(aabb._max.z) });
				float extrude = std::max(0.001f, magnitude * (32.0f * FLT_EPSILON));
				// GGMAX BR-0046: Occlusion Margin - widen the box by a fixed ANGLE (a fraction of its
				// distance), so it peeks out SIDEWAYS from behind an occluder before the object does and the
				// late query result has already said "visible" by the time the object shows.
				// ★ Widening alone also pulls the box's near side toward the camera, in front of whatever
				// stands just before it - a prop 1 unit behind a wall would never be culled again. So the
				// widened box is also pushed AWAY from the eye along the eye->centre direction by
				// m * (|dx|+|dy|+|dz|) (unit direction), clamped per axis (below): its nearest depth along that
				// direction stays the original box's (a little nearer on diagonals), and mostly only the
				// sideways extent grows (the centre stays on the same pixel).
				// Capped at half the box's per-axis distance from the eye: a box grown around the camera draws
				// only faces behind it, which can read occluded for an object right in front of you.
				XMFLOAT3 gg_margin_shift = XMFLOAT3(0, 0, 0);
				if (wi::scene::gg_occlusion_margin > 0)
				{
					const XMFLOAT3 c = aabb.getCenter();
					const float dx = c.x - camera.Eye.x, dy = c.y - camera.Eye.y, dz = c.z - camera.Eye.z;
					const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
					const float cheb = std::max({
						std::max({ aabb._min.x - camera.Eye.x, camera.Eye.x - aabb._max.x, 0.0f }),
						std::max({ aabb._min.y - camera.Eye.y, camera.Eye.y - aabb._max.y, 0.0f }),
						std::max({ aabb._min.z - camera.Eye.z, camera.Eye.z - aabb._max.z, 0.0f }) });
					const float margin = std::min(wi::scene::gg_occlusion_margin * dist, 0.5f * cheb);
					if (margin > extrude && dist > 0)
					{
						const float inv = 1.0f / dist;
						const float ux = dx * inv, uy = dy * inv, uz = dz * inv;
						const float push = margin * (std::abs(ux) + std::abs(uy) + std::abs(uz));
						// ★ Per axis the push can exceed the widening (up to 1.37x on a diagonal), which would
						// sink the box's near face BEHIND the object's own surface - a floor tile seen at 45
						// degrees then reads occluded by itself. Clamp each axis so the box always still holds
						// the object plus the stock guard; on diagonals the near side then comes slightly
						// toward the eye, which only makes the test more conservative.
						const float lim = margin - extrude;   // extrude = the stock guard here
						gg_margin_shift = XMFLOAT3(
							std::clamp(ux * push, -lim, lim),
							std::clamp(uy * push, -lim, lim),
							std::clamp(uz * push, -lim, lim));
						extrude = margin;
					}
				}
				aabb._min.x -= extrude;
				aabb._min.y -= extrude;
				aabb._min.z -= extrude;
				aabb._max.x += extrude;
				aabb._max.y += extrude;
				aabb._max.z += extrude;
				aabb._min.x += gg_margin_shift.x; aabb._max.x += gg_margin_shift.x; // GGMAX BR-0046 (0 when off)
				aabb._min.y += gg_margin_shift.y; aabb._max.y += gg_margin_shift.y;
				aabb._min.z += gg_margin_shift.z; aabb._max.z += gg_margin_shift.z;
				const XMMATRIX transform = aabb.getAsBoxMatrix() * VP;
				device->PushConstants(&transform, sizeof(transform), cmd);

				// render bounding box to later read the occlusion status
				device->QueryBegin(&queryHeap, queryIndex, cmd);
				device->Draw(14, 0, cmd);
				device->QueryEnd(&queryHeap, queryIndex, cmd);
			}
		}

		device->EventEnd(cmd);
	}

	if (!vis.visibleLights.empty())
	{
		device->EventBegin("Occlusion Culling Lights", cmd);

		for (uint32_t lightIndex : vis.visibleLights)
		{
			const LightComponent& light = vis.scene->lights[lightIndex];
			if (light.occlusionquery >= 0)
			{
				uint32_t queryIndex = (uint32_t)light.occlusionquery;
				const AABB& aabb = vis.scene->aabb_lights[lightIndex];
				const XMMATRIX transform = aabb.getAsBoxMatrix() * VP;
				device->PushConstants(&transform, sizeof(transform), cmd);

				device->QueryBegin(&queryHeap, queryIndex, cmd);
				device->Draw(14, 0, cmd);
				device->QueryEnd(&queryHeap, queryIndex, cmd);
			}
		}

		device->EventEnd(cmd);
	}

	if (vis.scene->weather.IsOceanEnabled())
	{
		int queryIndex = vis.scene->ocean.occlusionQueries[query_write];
		if (queryIndex >= 0)
		{
			device->EventBegin("Occlusion Culling Ocean", cmd);

			device->QueryBegin(&queryHeap, queryIndex, cmd);
			vis.scene->ocean.RenderForOcclusionTest(camera, cmd);
			device->QueryEnd(&queryHeap, queryIndex, cmd);

			device->EventEnd(cmd);
		}
	}

	wi::profiler::EndRange(range); // Occlusion Culling Render
}
bool GG_OcclusionSecondChanceActive(const Visibility& vis)
{
	// GGMAX BR-0056: see DRAWSCENE_GG_SECOND_CHANCE. Every condition OcclusionCulling_Render/Resolve test before they
	// write the queries and the predication buffer, plus the setting and predication support.
	return wi::scene::gg_occlusion_second_chance
		&& GetOcclusionCullingEnabled()
		&& (vis.flags & Visibility::ALLOW_OCCLUSION_CULLING)
		&& !GetFreezeCullingCameraEnabled()
		&& vis.scene != nullptr
		&& vis.scene->queryHeap.IsValid()
		&& vis.scene->queryPredicationBuffer.IsValid()
		&& !vis.visibleObjects.empty()
		&& device->CheckCapability(GraphicsDeviceCapability::PREDICATION);
}
void OcclusionCulling_Resolve(const Visibility& vis, CommandList cmd)
{
	if (!GetOcclusionCullingEnabled() || GetFreezeCullingCameraEnabled() || !vis.scene->queryHeap.IsValid())
	{
		return;
	}
	if (vis.visibleObjects.empty() && vis.visibleLights.empty() && !vis.scene->weather.IsOceanEnabled())
	{
		return;
	}

	int query_write = vis.scene->queryheap_idx;
	const GPUQueryHeap& queryHeap = vis.scene->queryHeap;
	uint32_t queryCount = vis.scene->queryAllocator.load();
	if (queryCount == 0)
	{
		// GGMAX BR-0056 review: nothing was queried (now reachable when the No-Occlusion Radius covers every visible
		// object and there is no light or ocean query) - a zero-size resolve plus a COPY_DST->PREDICATION barrier on a
		// buffer that decayed to COMMON would be invalid. Nothing reads the buffers: no object or light has a query.
		return;
	}

	// Resolve into readback buffer:
	device->QueryResolve(
		&queryHeap,
		0,
		queryCount,
		&vis.scene->queryResultBuffer[query_write],
		0ull,
		cmd
	);

	if (device->CheckCapability(GraphicsDeviceCapability::PREDICATION))
	{
		// Resolve into predication buffer:
		device->QueryResolve(
			&queryHeap,
			0,
			queryCount,
			&vis.scene->queryPredicationBuffer,
			0ull,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&vis.scene->queryPredicationBuffer, ResourceState::COPY_DST, ResourceState::PREDICATION),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
	}
}

void DrawWaterRipples(const Visibility& vis, CommandList cmd)
{
	// remove camera jittering
	CameraComponent cam = *vis.camera;
	cam.jitter = XMFLOAT2(0, 0);
	cam.UpdateCamera();
	const XMMATRIX VP = cam.GetViewProjection();

	XMVECTOR vvv = abs(vis.reflectionPlane.x) > 0.99f ? XMVectorSet(0, 1, 0, 0) : XMVectorSet(1, 0, 0, 0);
	XMVECTOR dir = XMLoadFloat4(&vis.reflectionPlane);
	XMMATRIX R = XMMatrixLookToLH(XMVectorZero(), dir, XMVector3Cross(vvv, dir));

	device->EventBegin("Water Ripples", cmd);
	for(auto& x : vis.scene->waterRipples)
	{
		x.params.customRotation = &R;
		x.params.customProjection = &VP;
		x.Draw(cmd);
	}
	device->EventEnd(cmd);
}



bool GG_AnyDistortion(const Visibility& vis)
{
	if (!gg_skip_output_clears || vis.scene->weather.rain_amount > 0) // rain draws into it too
		return true;
	for (uint32_t emitterIndex : vis.visibleEmitters)
	{
		if (vis.scene->emitters[emitterIndex].shaderType == wi::EmittedParticleSystem::SOFT_DISTORTION)
			return true;
	}
	for (size_t i = 0; i < vis.scene->sprites.GetCount(); ++i)
	{
		const wi::Sprite& sprite = vis.scene->sprites[i];
		if (!sprite.IsHidden() && sprite.params.isExtractNormalMapEnabled())
			return true;
	}
	return false;
}
void DrawSoftParticles(
	const Visibility& vis,
	bool distortion,
	CommandList cmd
)
{
	auto range = distortion ?
		wi::profiler::BeginRangeGPU("EmittedParticles - Render (Distortion)", cmd) :
		wi::profiler::BeginRangeGPU("EmittedParticles - Render", cmd);

	BindCommonResources(cmd);

	size_t emitterCount = vis.visibleEmitters.size();
	// GGMAX BR-0028: the main-camera pass of a frame whose transparents interleaved emitters - draw only those still left
	const bool gg_skip_drawn = !distortion && !gg_ei.open && gg_ei.vis == &vis && gg_ei.cmd == cmd.internal_state
		&& gg_ei.frame == device->GetFrameCount() && gg_ei.drawn.size() == emitterCount;
	if (emitterCount > 0)
	{
		// Sort emitters based on distance:
		assert(emitterCount < 0x0000FFFF); // watch out for sorting hash truncation!
		static thread_local wi::vector<uint32_t> emitterSortingHashes;
		emitterSortingHashes.resize(emitterCount);
		for (size_t i = 0; i < emitterCount; ++i)
		{
			const uint32_t emitterIndex = vis.visibleEmitters[i];
			const wi::EmittedParticleSystem& emitter = vis.scene->emitters[emitterIndex];
			float distance = wi::math::DistanceEstimated(emitter.center, vis.camera->Eye);
			emitterSortingHashes[i] = 0;
			emitterSortingHashes[i] |= (uint32_t)i & 0x0000FFFF;
			emitterSortingHashes[i] |= (uint32_t)XMConvertFloatToHalf(distance) << 16u;
		}
		std::sort(emitterSortingHashes.begin(), emitterSortingHashes.end(), std::greater<uint32_t>());

		for (size_t i = 0; i < emitterCount; ++i)
		{
			if (gg_skip_drawn && gg_ei.drawn[emitterSortingHashes[i] & 0x0000FFFF])
				continue; // GGMAX BR-0028: already drawn between the transparent batches
			const uint32_t emitterIndex = vis.visibleEmitters[emitterSortingHashes[i] & 0x0000FFFF];
			const wi::EmittedParticleSystem& emitter = vis.scene->emitters[emitterIndex];
			const Entity entity = vis.scene->emitters.GetEntity(emitterIndex);
			const MaterialComponent* material = vis.scene->materials.GetComponent(entity);
			if (material == nullptr)
				continue;

			if (distortion && emitter.shaderType == wi::EmittedParticleSystem::SOFT_DISTORTION)
			{
				emitter.Draw(*material, cmd);
			}
			else if (!distortion && (emitter.shaderType == wi::EmittedParticleSystem::SOFT || emitter.shaderType == wi::EmittedParticleSystem::SOFT_LIGHTING || emitter.shaderType == wi::EmittedParticleSystem::SIMPLE || IsWireRender()))
			{
				emitter.Draw(*material, cmd);
			}
		}
	}

	if (distortion && vis.scene->weather.rain_amount > 0)
	{
		// Draw with distortion shader override:
		EmittedParticleSystem::PARTICLESHADERTYPE shader = EmittedParticleSystem::PARTICLESHADERTYPE::SOFT_DISTORTION;
		vis.scene->rainEmitter.Draw(vis.scene->rainMaterial, cmd, &shader);
	}
	else if (!distortion && vis.scene->weather.rain_amount > 0)
	{
		// Draw normally
		vis.scene->rainEmitter.Draw(vis.scene->rainMaterial, cmd);
	}

	device->BindShadingRate(ShadingRate::RATE_1X1, cmd);

	if (gg_skip_drawn)
	{
		gg_ei.vis = nullptr; // GGMAX BR-0028: consumed - a later call this frame (none today) draws everything again
		gg_ei.drawn.clear();
	}

	wi::profiler::EndRange(range);
}
void DrawSpritesAndFonts(
	const Scene& scene,
	const CameraComponent& camera,
	bool distortion,
	CommandList cmd
)
{
	if (scene.sprites.GetCount() == 0 && scene.fonts.GetCount() == 0)
		return;
	if (distortion)
	{
		device->EventBegin("Sprites and Fonts (distortion)", cmd);
	}
	else
	{
		device->EventBegin("Sprites and Fonts", cmd);
	}
	const XMMATRIX VP = camera.GetViewProjection();
	const XMMATRIX R = XMLoadFloat3x3(&camera.rotationMatrix);
	enum TYPE // ordering of the enums is important, it is designed to prioritize font on top of sprite rendering if distance is the same
	{
		FONT,
		SPRITE,
	};
	union DistanceSorter {
		struct
		{
			uint64_t id : 32;
			uint64_t type : 16;
			uint64_t distance : 16;
		} bits;
		uint64_t raw;
		static_assert(sizeof(bits) == sizeof(raw));
	};
	static thread_local wi::vector<uint64_t> distance_sorter;
	distance_sorter.clear();
	for (size_t i = 0; i < scene.sprites.GetCount(); ++i)
	{
		const wi::Sprite& sprite = scene.sprites[i];
		if (sprite.IsHidden())
			continue;
		if (sprite.params.isExtractNormalMapEnabled() != distortion)
			continue;
		DistanceSorter sorter = {};
		sorter.bits.id = uint32_t(i);
		sorter.bits.type = SPRITE;
		Entity entity = scene.sprites.GetEntity(i);
		const TransformComponent* transform = scene.transforms.GetComponent(entity);
		if (transform != nullptr)
		{
			sorter.bits.distance = XMConvertFloatToHalf(wi::math::DistanceEstimated(transform->GetPosition(), camera.Eye));
		}
		distance_sorter.push_back(sorter.raw);
	}
	if (!distortion)
	{
		for (size_t i = 0; i < scene.fonts.GetCount(); ++i)
		{
			const wi::SpriteFont& font = scene.fonts[i];
			if (font.IsHidden())
				continue;
			AABB aabb = scene.aabb_fonts[i];
			Entity entity = scene.fonts.GetEntity(i);
			const TransformComponent* transform = scene.transforms.GetComponent(entity);
			float scale = 1;
			if (font.IsCameraScaling())
			{
				if (transform != nullptr)
				{
					scale *= 0.05f * wi::math::Distance(transform->GetPosition(), camera.Eye);
				}
			}
			aabb = aabb * scale;
			XMMATRIX M = XMMatrixIdentity();
			if (transform != nullptr)
			{
				M = transform->GetWorldMatrix();
			}
			if (font.IsCameraFacing())
			{
				M = R * M;
			}
			aabb = aabb.transform(M);
			//DrawBox(aabb);
			if (!camera.frustum.CheckBoxFast(aabb))
				continue;
			DistanceSorter sorter = {};
			sorter.bits.id = uint32_t(i);
			sorter.bits.type = FONT;
			if (transform != nullptr)
			{
				sorter.bits.distance = XMConvertFloatToHalf(wi::math::DistanceEstimated(transform->GetPosition(), camera.Eye));
			}
			distance_sorter.push_back(sorter.raw);
		}
	}
	std::sort(distance_sorter.begin(), distance_sorter.end(), std::greater<uint64_t>());
	for (auto& x : distance_sorter)
	{
		DistanceSorter sorter = {};
		sorter.raw = x;
		XMMATRIX M = VP;
		Entity entity = INVALID_ENTITY;
		const TransformComponent* transform = nullptr;

		switch (sorter.bits.type)
		{
		default:
		case SPRITE:
		{
			const wi::Sprite& sprite = scene.sprites[sorter.bits.id];
			wi::image::Params params = sprite.params;
			entity = scene.sprites.GetEntity(sorter.bits.id);
			transform = scene.transforms.GetComponent(entity);
			if (transform != nullptr)
			{
				M = XMLoadFloat4x4(&transform->world) * M;
				if (sprite.IsCameraScaling())
				{
					float scale = 0.05f * wi::math::Distance(transform->GetPosition(), camera.Eye);
					M = XMMatrixScaling(scale, scale, scale) * M;
				}
			}
			if (sprite.IsCameraFacing())
			{
				M = R * M;
			}
			params.customProjection = &M;
			if (sprite.maskResource.IsValid())
			{
				params.setMaskMap(&sprite.maskResource.GetTexture());
			}
			else
			{
				params.setMaskMap(nullptr);
			}
			wi::image::Draw(sprite.GetTexture(), params, cmd);
		}
		break;
		case FONT:
		{
			const wi::SpriteFont& font = scene.fonts[sorter.bits.id];
			wi::font::Params params = font.params;
			entity = scene.fonts.GetEntity(sorter.bits.id);
			transform = scene.transforms.GetComponent(entity);
			if (transform != nullptr)
			{
				M = XMLoadFloat4x4(&transform->world) * M;
				if (font.IsCameraScaling())
				{
					float scale = 0.05f * wi::math::Distance(transform->GetPosition(), camera.Eye);
					M = XMMatrixScaling(scale, scale, scale) * M;
				}
			}
			if (font.IsCameraFacing())
			{
				M = R * M;
			}
			params.customProjection = &M;
			wi::font::Draw(font.GetText().c_str(), font.GetCurrentTextLength(), params, cmd);
		}
		break;
		}
	}
	device->EventEnd(cmd);
}
void DrawLightVisualizers(
	const Visibility& vis,
	CommandList cmd,
	uint32_t instance_replication
)
{
	if (!vis.visibleLights.empty())
	{
		device->EventBegin("Light Visualizer Render", cmd);

		BindCommonResources(cmd);

		XMMATRIX camrot = XMLoadFloat3x3(&vis.camera->rotationMatrix);

		for (int type = LightComponent::POINT; type < LightComponent::LIGHTTYPE_COUNT; ++type)
		{
			device->BindPipelineState(&PSO_lightvisualizer[type], cmd);

			for (uint32_t lightIndex : vis.visibleLights)
			{
				const LightComponent& light = vis.scene->lights[lightIndex];

				if (light.GetType() == type && light.IsVisualizerEnabled())
				{
					VolumeLightCB lcb;
					lcb.xLightColor = XMFLOAT4(light.color.x, light.color.y, light.color.z, 1);
					lcb.xLightEnerdis = XMFLOAT4(light.intensity, light.GetRange(), light.outerConeAngle, light.intensity);

					if (type == LightComponent::POINT)
					{
						const float sphere_volume = std::max(1.0f, wi::math::SphereVolume(light.radius));
						lcb.xLightColor.x *= light.intensity / sphere_volume;
						lcb.xLightColor.y *= light.intensity / sphere_volume;
						lcb.xLightColor.z *= light.intensity / sphere_volume;
						lcb.xLightEnerdis.w = light.GetRange() * 0.025f; // scale
						XMStoreFloat4x4(&lcb.xLightWorld,
							XMMatrixScaling(lcb.xLightEnerdis.w, lcb.xLightEnerdis.w, lcb.xLightEnerdis.w)*
							camrot*
							XMMatrixTranslationFromVector(XMLoadFloat3(&light.position))
						);
						device->BindDynamicConstantBuffer(lcb, CB_GETBINDSLOT(VolumeLightCB), cmd);

						uint32_t vertexCount = vertexCount_uvsphere;
						uint32_t segmentCount_cylinder = 32;
						if (light.length > 0)
						{
							vertexCount += segmentCount_cylinder * 2 * 3;
						}
						GraphicsDevice::GPUAllocation allocation = device->AllocateGPU(vertexCount * sizeof(float4), cmd);
						float4* dst = (float4*)allocation.data;
						float rad = std::max(0.025f, light.radius);
						if (light.length > 0)
						{
							// Capsule from two half spheres and an uncapped cylinder:
							XMMATRIX M =
								XMMatrixScaling(rad, rad, rad) *
								XMMatrixTranslation(-light.length * 0.5f, 0, 0) *
								XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
								XMMatrixTranslation(light.position.x, light.position.y, light.position.z)
								;
							for (uint32_t i = 0; i < vertexCount_uvsphere; i += 3)
							{
								if (UVSPHERE[i].x <= 0.01f && UVSPHERE[i + 1].x <= 0.01f && UVSPHERE[i + 2].x <= 0.01f)
								{
									XMVECTOR pos = XMLoadFloat4(&UVSPHERE[i]);
									pos = XMVector3Transform(pos, M);
									XMStoreFloat4(dst, pos);
									dst++;
									pos = XMLoadFloat4(&UVSPHERE[i + 1]);
									pos = XMVector3Transform(pos, M);
									XMStoreFloat4(dst, pos);
									dst++;
									pos = XMLoadFloat4(&UVSPHERE[i + 2]);
									pos = XMVector3Transform(pos, M);
									XMStoreFloat4(dst, pos);
									dst++;
								}
							}
							M =
								XMMatrixScaling(rad, rad, rad) *
								XMMatrixTranslation(light.length * 0.5f, 0, 0) *
								XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
								XMMatrixTranslation(light.position.x, light.position.y, light.position.z)
								;
							for (uint32_t i = 0; i < vertexCount_uvsphere; i += 3)
							{
								if (UVSPHERE[i].x >= -0.01f && UVSPHERE[i + 1].x >= -0.01f && UVSPHERE[i + 2].x >= -0.01f)
								{
									XMVECTOR pos = XMLoadFloat4(&UVSPHERE[i]);
									pos = XMVector3Transform(pos, M);
									XMStoreFloat4(dst, pos);
									dst++;
									pos = XMLoadFloat4(&UVSPHERE[i + 1]);
									pos = XMVector3Transform(pos, M);
									XMStoreFloat4(dst, pos);
									dst++;
									pos = XMLoadFloat4(&UVSPHERE[i + 2]);
									pos = XMVector3Transform(pos, M);
									XMStoreFloat4(dst, pos);
									dst++;
								}
							}
							M =
								XMMatrixScaling(light.length * 0.5f, rad, rad) *
								XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
								XMMatrixTranslation(light.position.x, light.position.y, light.position.z)
								;
							for (uint32_t i = 0; i < segmentCount_cylinder; ++i)
							{
								float t1 = float(i) / segmentCount_cylinder * XM_2PI;
								float t2 = float(i + 1) / segmentCount_cylinder * XM_2PI;
								XMVECTOR pos = XMVectorSet(-1, std::sin(t1), std::cos(t1), 1);
								pos = XMVector3Transform(pos, M);
								XMStoreFloat4(dst, pos);
								dst++;
								pos = XMVectorSet(1, std::sin(t2), std::cos(t2), 1);
								pos = XMVector3Transform(pos, M);
								XMStoreFloat4(dst, pos);
								dst++;
								pos = XMVectorSet(1, std::sin(t1), std::cos(t1), 1);
								pos = XMVector3Transform(pos, M);
								XMStoreFloat4(dst, pos);
								dst++;
								pos = XMVectorSet(-1, std::sin(t1), std::cos(t1), 1);
								pos = XMVector3Transform(pos, M);
								XMStoreFloat4(dst, pos);
								dst++;
								pos = XMVectorSet(-1, std::sin(t2), std::cos(t2), 1);
								pos = XMVector3Transform(pos, M);
								XMStoreFloat4(dst, pos);
								dst++;
								pos = XMVectorSet(1, std::sin(t2), std::cos(t2), 1);
								pos = XMVector3Transform(pos, M);
								XMStoreFloat4(dst, pos);
								dst++;
							}
						}
						else
						{
							// Sphere:
							XMMATRIX M =
								XMMatrixScaling(rad, rad, rad) *
								XMMatrixTranslation(-light.length * 0.5f, 0, 0) *
								XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
								XMMatrixTranslation(light.position.x, light.position.y, light.position.z)
								;
							for (uint32_t i = 0; i < vertexCount_uvsphere; ++i)
							{
								XMVECTOR pos = XMLoadFloat4(&UVSPHERE[i]);
								pos = XMVector3Transform(pos, M);
								XMStoreFloat4(dst, pos);
								dst++;
							}
						}
						const GPUBuffer* vbs[] = {
							&allocation.buffer,
						};
						const uint32_t strides[] = {
							sizeof(float4),
						};
						const uint64_t offsets[] = {
							allocation.offset,
						};
						device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

						device->DrawInstanced(vertexCount, instance_replication, 0, 0, cmd);
					}
					else if (type == LightComponent::SPOT)
					{
						if (light.innerConeAngle > 0)
						{
							float coneS = (float)(std::min(light.innerConeAngle, light.outerConeAngle) * 2 / XM_PIDIV4);
							lcb.xLightEnerdis.w = light.GetRange() * 0.1f; // scale
							XMStoreFloat4x4(&lcb.xLightWorld,
								XMMatrixScaling(coneS * lcb.xLightEnerdis.w, lcb.xLightEnerdis.w, coneS * lcb.xLightEnerdis.w) *
								XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
								XMMatrixTranslationFromVector(XMLoadFloat3(&light.position))
							);

							device->BindDynamicConstantBuffer(lcb, CB_GETBINDSLOT(VolumeLightCB), cmd);

							device->Draw(vertexCount_cone, 0, cmd);
						}

						float coneS = (float)(light.outerConeAngle * 2 / XM_PIDIV4);
						lcb.xLightEnerdis.w = light.GetRange() * 0.1f; // scale
						XMStoreFloat4x4(&lcb.xLightWorld,
							XMMatrixScaling(coneS*lcb.xLightEnerdis.w, lcb.xLightEnerdis.w, coneS*lcb.xLightEnerdis.w)*
							XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation))*
							XMMatrixTranslationFromVector(XMLoadFloat3(&light.position))
						);

						device->BindDynamicConstantBuffer(lcb, CB_GETBINDSLOT(VolumeLightCB), cmd);

						device->DrawInstanced(vertexCount_cone, instance_replication, 0, 0, cmd);
					}
					else if (type == LightComponent::RECTANGLE)
					{
						lcb.xLightEnerdis.y = (float)light.maskTexDescriptor;
						lcb.xLightEnerdis.z = light.length;
						lcb.xLightEnerdis.w = light.height;
						XMStoreFloat4x4(&lcb.xLightWorld,
							XMMatrixScaling(light.length * 0.5f, light.height * 0.5f, 1) *
							XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
							XMMatrixTranslationFromVector(XMLoadFloat3(&light.position))
						);

						device->BindDynamicConstantBuffer(lcb, CB_GETBINDSLOT(VolumeLightCB), cmd);

						device->DrawInstanced(4, instance_replication, 0, 0, cmd);
					}
				}
			}

		}

		device->EventEnd(cmd);

	}
}
void DrawVolumeLights(
	const Visibility& vis,
	CommandList cmd
)
{
	if (vis.visibleLights.empty())
		return;

	device->EventBegin("Volumetric Light Render", cmd);

	BindCommonResources(cmd);

	XMMATRIX VP = vis.camera->GetViewProjection();
	const XMVECTOR CamPos = vis.camera->GetEye();

	for (int type = 0; type < LightComponent::LIGHTTYPE_COUNT; ++type)
	{
		const PipelineState& pso = PSO_volumetriclight[type];

		if (!pso.IsValid())
			continue;

		device->BindPipelineState(&pso, cmd);

		int type_idx = -1;
		for (size_t i = 0; i < vis.visibleLights.size(); ++i)
		{
			const uint32_t lightIndex = vis.visibleLights[i];
			const LightComponent& light = vis.scene->lights[lightIndex];
			if (light.GetType() != type)
				continue;
			type_idx++;

			if (!light.IsVolumetricsEnabled())
				continue;

			switch (type)
			{
			case LightComponent::DIRECTIONAL:
			{
				MiscCB miscCb;
				miscCb.g_xColor.x = float(type_idx);
				miscCb.g_xColor.y = light.volumetric_boost;
				device->BindDynamicConstantBuffer(miscCb, CB_GETBINDSLOT(MiscCB), cmd);

				device->Draw(3, 0, cmd); // full screen triangle
			}
			break;
			case LightComponent::POINT:
			{
				MiscCB miscCb;
				miscCb.g_xColor.x = float(type_idx);
				miscCb.g_xColor.y = light.volumetric_boost;
				float sca = light.GetRange() + 1;
				XMStoreFloat4x4(&miscCb.g_xTransform, XMMatrixScaling(sca, sca, sca) * XMMatrixTranslationFromVector(XMLoadFloat3(&light.position)) * VP);
				device->BindDynamicConstantBuffer(miscCb, CB_GETBINDSLOT(MiscCB), cmd);

				device->Draw(240, 0, cmd); // icosphere
			}
			break;
			case LightComponent::SPOT:
			{
				MiscCB miscCb;
				miscCb.g_xColor.x = float(type_idx);
				miscCb.g_xColor.y = light.volumetric_boost;

				uint packed = wi::math::pack_half2(std::pow(std::sin(light.outerConeAngle), 2.0f), std::pow(std::cos(light.outerConeAngle), 2.0f));
				std::memcpy(&miscCb.g_xColor.z, &packed, sizeof(packed));

				const XMVECTOR LightPos = XMLoadFloat3(&light.position);
				const XMVECTOR LightDirection = XMLoadFloat3(&light.direction);
				const XMVECTOR L = XMVector3Normalize(LightPos - CamPos);
				const float spot_factor = XMVectorGetX(XMVector3Dot(L, LightDirection));
				const float spot_cutoff = std::cos(light.outerConeAngle);
				miscCb.g_xColor.w = (spot_factor < spot_cutoff) ? 1.0f : 0.0f;

				const float coneS = (const float)(light.outerConeAngle * 2 / XM_PIDIV4);
				XMStoreFloat4x4(&miscCb.g_xTransform,
					XMMatrixScaling(coneS * light.GetRange(), light.GetRange(), coneS * light.GetRange()) *
					XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
					XMMatrixTranslationFromVector(LightPos) *
					VP
				);
				device->BindDynamicConstantBuffer(miscCb, CB_GETBINDSLOT(MiscCB), cmd);

				device->Draw(192, 0, cmd); // cone
			}
			break;
			case LightComponent::RECTANGLE:
			{
				MiscCB miscCb;
				miscCb.g_xColor.x = float(type_idx);
				miscCb.g_xColor.y = light.volumetric_boost;

				const XMVECTOR LightPos = XMLoadFloat3(&light.position);

				XMStoreFloat4x4(&miscCb.g_xTransform,
					XMMatrixScaling(light.GetRange(), light.GetRange(), light.GetRange()) *
					XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation)) *
					XMMatrixTranslationFromVector(LightPos) *
					VP
				);
				device->BindDynamicConstantBuffer(miscCb, CB_GETBINDSLOT(MiscCB), cmd);

				device->Draw(14, 0, cmd); // cube
			}
			break;
			}
		}

	}

	device->EventEnd(cmd);
}
void DrawLensFlares(
	const Visibility& vis,
	CommandList cmd,
	const Texture* texture_directional_occlusion
)
{
	if (IsWireRender())
		return;

	device->EventBegin("Lens Flares", cmd);

	BindCommonResources(cmd);

	for (uint32_t lightIndex : vis.visibleLights)
	{
		const LightComponent& light = vis.scene->lights[lightIndex];

		if (!light.lensFlareRimTextures.empty())
		{
			XMVECTOR POS;

			if (light.GetType() == LightComponent::DIRECTIONAL)
			{
				// directional light flare will be placed at infinite position along direction vector:
				XMVECTOR D = XMVector3Normalize(-XMVector3Transform(XMVectorSet(0, 1, 0, 1), XMMatrixRotationQuaternion(XMLoadFloat4(&light.rotation))));
				if (XMVectorGetX(XMVector3Dot(D, XMVectorSet(0, -1, 0, 0))) < 0)
					continue; // sun below horizon, skip lensflare
				POS = vis.camera->GetEye() + D * -vis.camera->zFarP;

				// Directional light can use occlusion texture (eg. clouds):
				if (texture_directional_occlusion == nullptr)
				{
					device->BindResource(wi::texturehelper::getWhite(), 0, cmd);
				}
				else
				{
					device->BindResource(texture_directional_occlusion, 0, cmd);
				}
			}
			else
			{
				// point and spotlight flare will be placed to the source position:
				POS = XMLoadFloat3(&light.position);

				// not using occlusion texture
				device->BindResource(wi::texturehelper::getWhite(), 0, cmd);
			}

			if (XMVectorGetX(XMVector3Dot(XMVectorSubtract(POS, vis.camera->GetEye()), vis.camera->GetAt())) > 0) // check if the camera is facing towards the flare or not
			{
				device->BindPipelineState(&PSO_lensflare, cmd);

				// Get the screen position of the flare:
				XMVECTOR flarePos = XMVector3Project(POS, 0, 0, 1, 1, 1, 0, vis.camera->GetProjection(), vis.camera->GetView(), XMMatrixIdentity());

				LensFlarePush cb;
				XMStoreFloat3(&cb.xLensFlarePos, flarePos);

				uint32_t i = 0;
				for (auto& x : light.lensFlareRimTextures)
				{
					if (x.IsValid())
					{
						// pre-baked offsets
						// These values work well for me, but should be tweakable
						static const float mods[] = { 1.0f,0.55f,0.4f,0.1f,-0.1f,-0.3f,-0.5f };
						if (i >= arraysize(mods))
							break;

						cb.xLensFlareOffset = mods[i];
						cb.xLensFlareSize.x = (float)x.GetTexture().desc.width;
						cb.xLensFlareSize.y = (float)x.GetTexture().desc.height;

						device->PushConstants(&cb, sizeof(cb), cmd);

						device->BindResource(&x.GetTexture(), 1, cmd);
						device->Draw(4, 0, cmd);
						i++;
					}
				}
			}

		}

	}

	device->EventEnd(cmd);
}


// GGMAX 3.66: arm a ONE-SHOT shrink of the shadow atlas, for the next level.
//
// THE ALLOCATION IS GROW-ONLY (see UpdateVisibility): nothing anywhere ever made the atlas
// smaller, so one light-heavy level pinned its size for the rest of the process - 16384x4096 =
// 260 MB across the hub demos, on levels whose own packer wants 20 MB.
//
// ⚠ THE OBVIOUS IMPLEMENTATION IS WRONG AND I SHIPPED IT FIRST. Releasing the atlas here does
// not work: the caller runs in the game-logic Update phase and the atlas is REBUILT IN THE SAME
// FRAME, while the scene still holds the OUTGOING level's state - in particular
// max_shadow_resolution_2D, which the incoming level's visuals have not been applied to yet. The
// new atlas therefore captures the previous level's cascade resolution and, being grow-only,
// keeps it. Traced: releasing at a level load produced "release was 12288x4096" and "create ->
// 12288x4096" on the SAME frame, for a level whose settled sun rect is 512x512.
// The order cannot be fixed by moving the call, because "after the new level's visuals have been
// applied" is not a point the loader exposes.
//
// So: do not release, ARM. The allocation is allowed to shrink once, whenever the packer next
// asks for at most half the current atlas - which happens naturally after the new level's visuals
// land and its own, smaller, shadow rects are packed. Order-independent by construction.
// A shrink is the same CreateTexture on the same global at the same point in the frame as the
// grow the engine already does whenever a level gets heavier, so it adds no new risk.
void GG_ArmShadowAtlasShrink()
{
	gg_shadowAtlasShrinkStreak = 0; // GGMAX 3.69: a new level starts its settle run afresh
	gg_shadowAtlasShrinkArmed = true;
	gg_shadowAtlasShrinkReports = 0;
	gg_atlas_trace("GGATLAS arm: shrink armed");
}

void SetShadowProps2D(int resolution)
{
	max_shadow_resolution_2D = resolution;
}
void SetShadowPropsCube(int resolution)
{
	max_shadow_resolution_cube = resolution;
}
void SetLocalShadowBudget(int maxSpotShadows, int maxPointShadows)
{
	localShadowBudgetSpot = maxSpotShadows;
	localShadowBudgetPoint = maxPointShadows;
}
void SetShadowPropsSpot(int resolution)
{
	max_shadow_resolution_spot = resolution;
}
void GetLocalShadowStats(int& granted, int& capped, int& rendered)
{
	granted = localShadowGrantedCount;
	capped = localShadowCappedCount;
	rendered = localShadowRenderedCount;
}
void GetLocalShadowLayoutStats(uint32_t& renderedTotal, uint32_t& stickyKept, uint32_t& stickyFailTotal)
{
	renderedTotal = gg_localShadowRenderedTotal;
	stickyKept = gg_localShadowStickyKept;
	stickyFailTotal = gg_localShadowStickyFailTotal;
}
void GetLocalShadowUnseenStats(uint32_t& unseenNow, uint32_t& skippedTotal, uint32_t& revealTotal, uint32_t& staleNow, int& feedbackAge)
{
	unseenNow = gg_unseenNow;
	skippedTotal = gg_unseenSkippedTotal;
	revealTotal = gg_unseenRevealTotal;
	staleNow = (uint32_t)ggUnseenStale.size();
	feedbackAge = ggLightSeenFeedbackFrame == ~0ull ? -1 : (int)(device->GetFrameCount() - ggLightSeenFeedbackFrame);
}
uint64_t GetTileLightStats(uint32_t stats[GG_TILESTAT_COUNT], wi::vector<std::pair<wi::ecs::Entity, uint32_t>>& perLight)
{
	std::scoped_lock lck(ggTileStatsLock);
	for (uint32_t k = 0; k < GG_TILESTAT_COUNT; ++k)
		stats[k] = ggTileStats[k];
	perLight = ggTileStatsPerLight;
	return ggTileStatsFrame;
}
uint32_t GetLocalShadowFullClearTotal()
{
	return gg_localShadowFullClearTotal;
}
void SetLocalShadowCachingEnabled(bool value)
{
	if (localShadowCachingEnabled != value)
	{
		localShadowCachingEnabled = value;
		localShadowInvalidate = true; // toggling caching -> force a clean full clear next decision
	}
}
bool GetLocalShadowCachingEnabled()
{
	return localShadowCachingEnabled;
}
void InvalidateLocalShadows()
{
	localShadowInvalidate = true; // level load / settings / resolution change -> refresh all cached local shadows
}
void SetShadowFarCascadeCull(bool value)
{
	shadowFarCascadeCull = value;
}
bool GetShadowFarCascadeCull()
{
	return shadowFarCascadeCull;
}

// ★ GGMAX 3.108/3.108b: the shadow distance fade, shared by the SUN, SPOT and POINT shadow gathers so
// a SHADOW_DISTANCE_FADE object fades (and stops casting) identically in all three.
// Writes the RenderBatch distance - the real eye distance, shifted by (fadeDistance -
// gg_shadow_fade_start) when the shadow is to start fading before the object does, so RenderMeshes'
// dither = (distance - fadeDistance) / radius reads (d - start) / radius - and returns false once the
// shadow has fully dissolved (RenderMeshes would skip it at 0.99): no batch, not a caster.
// Unflagged objects (or the lever off) get 0, the stock behaviour.
// The shift is applied only while fadeDistance is a real distance: RenderBatch clamps to the half
// range (65504), so a shift off a huge fadeDistance (harness SET_TREEMESHFADE 0 gives 1e30) would be
// lost to rounding - the game keeps its hard switch at the slider in that case.
static inline bool gg_ShadowFadeBatchDistance(const ObjectComponent& object, float distanceSq, float& outDistance)
{
	outDistance = 0.0f;
	if (!gg_shadow_distance_fade || !object.IsShadowDistanceFade())
		return true;
	outDistance = std::sqrt(distanceSq);
	if (object.fadeDistance < 65000.0f)
	{
		const float early = object.fadeDistance - object.gg_shadow_fade_start;
		if (early > 0.0f)
			outDistance += early;
	}
	if (object.radius > 0.0f && (outDistance - object.fadeDistance) / object.radius > 0.99f)
		return false;
	return true;
}

void DrawShadowmaps(
	const Visibility& vis,
	CommandList cmd
)
{
	if (IsWireRender() || !IsShadowsEnabled())
		return;
	if (!shadowMapAtlas.IsValid())
		return;
	if (vis.visibleLights.empty() && vis.scene->weather.rain_amount <= 0)
		return;

	device->EventBegin("DrawShadowmaps", cmd);
	auto range_cpu = wi::profiler::BeginRangeCPU("Shadowmap Rendering");
	auto range_gpu = wi::profiler::BeginRangeGPU("Shadowmap Rendering", cmd);

	const bool predicationRequest =
		device->CheckCapability(GraphicsDeviceCapability::PREDICATION) &&
		GetOcclusionCullingEnabled();

	const bool shadow_lod_override = IsShadowLODOverrideEnabled();

	BindCommonResources(cmd);

	BoundingFrustum cam_frustum;
	BoundingFrustum::CreateFromMatrix(cam_frustum, vis.camera->GetProjection());
	std::swap(cam_frustum.Near, cam_frustum.Far);
	cam_frustum.Transform(cam_frustum, vis.camera->GetInvView());
	XMStoreFloat4(&cam_frustum.Orientation, XMQuaternionNormalize(XMLoadFloat4(&cam_frustum.Orientation)));

	CameraCB cb;
	cb.init();

	const XMVECTOR EYE = vis.camera->GetEye();

	const uint32_t max_viewport_count = device->GetMaxViewportCount();

	//GGMAX delayed shadow cascades: valid only when this frame's decisions were
	//produced by UpdatePerFrameData (same frame). When active AND the atlas
	//layout is stable, the atlas is LOADED instead of cleared, every rect that
	//renders this frame clears itself with a scissored draw, and skipped
	//directional cascades keep last frame's contents.
	const bool ggDelayedShadows = delayedShadowCascadesEnabled
		&& delayedShadowState.active
		&& delayedShadowState.decisionFrame == device->GetFrameCount();
	gg_ds_draw_calls.fetch_add(1);   // GGMAX 3.165 instrument
	if (ggDelayedShadows) gg_ds_draw_delayed.fetch_add(1);
	if (ggDelayedShadows && delayedShadowState.fullClearThisFrame) gg_ds_draw_fullclear.fetch_add(1);
	// GG Phase 2 static-cache: persist the atlas when the local layout is unchanged so cached local
	// shadows survive. A full clear from EITHER the sun's delayed cascades OR a local structural change
	// forces everything to re-render this frame (consistent). When caching is off this is byte-identical
	// to the old ggLoadAtlas = ggDelayedShadows && !fullClearThisFrame.
	const bool wholeAtlasClear = localAtlasFullClear
		|| (ggDelayedShadows && delayedShadowState.fullClearThisFrame);
	const bool localCachingActive = localShadowCachingEnabled
		&& localShadowDecisionFrame == device->GetFrameCount()
		&& !wholeAtlasClear;
	const bool ggLoadAtlas = (ggDelayedShadows || localCachingActive) && !wholeAtlasClear;
	// GGMAX BR-0034: this frame's decision is being rendered (either its dirty set on a LOADed atlas, or everything on a
	// cleared one) - the next decision may trust the cache it adopted.
	if (localShadowCachingEnabled && localShadowDecisionFrame == device->GetFrameCount())
		localShadowDrawnDecision = localShadowDecisionFrame;
	// GGMAX BR-0034: while local shadows are cached, a rendered light must fill all its faces (no main-camera face cull,
	// no occlusion predication), or a face that turns into view later is served blank from the cache.
	const bool ggFillAllFaces = gg_LocalShadowCacheFillsAllFaces();

	const RenderPassImage rp[] = {
		RenderPassImage::DepthStencil(
			&shadowMapAtlas,
			ggLoadAtlas ? RenderPassImage::LoadOp::LOAD : RenderPassImage::LoadOp::CLEAR,
			RenderPassImage::StoreOp::STORE,
			ResourceState::SHADER_RESOURCE,
			ResourceState::DEPTHSTENCIL,
			ResourceState::SHADER_RESOURCE
		),
		RenderPassImage::RenderTarget(
			&shadowMapAtlas_Transparent,
			ggLoadAtlas ? RenderPassImage::LoadOp::LOAD : RenderPassImage::LoadOp::CLEAR,
			RenderPassImage::StoreOp::STORE,
			ResourceState::SHADER_RESOURCE,
			ResourceState::SHADER_RESOURCE
		),
	};
	// GGMAX 1.78: with the transparent atlas dropped there is no colour target — the shadow pass
	// becomes depth-only. The transparent entry is last, so the count alone selects it out.
	const uint32_t rp_count = shadowMapAtlas_Transparent.IsValid() ? (uint32_t)arraysize(rp) : 1u;
	device->RenderPassBegin(rp, rp_count, cmd);

	//GGMAX delayed shadow cascades: per-rect clears for everything that renders
	//this frame (all spot/point/rect lights + the directional cascades being
	//refreshed + the rain blocker). Anything else keeps last frame's texels.
	if (ggLoadAtlas)
	{
		device->EventBegin("Shadow atlas partial clears", cmd);
		device->BindPipelineState(&PSO_shadowClear_GG, cmd);
		auto ggClearRect = [&](int x, int y, int w, int h)
		{
			if (w <= 0 || h <= 0) return;
			Viewport vp;
			vp.top_left_x = float(x);
			vp.top_left_y = float(y);
			vp.width = float(w);
			vp.height = float(h);
			device->BindViewports(1, &vp, cmd);
			Rect sc;
			sc.from_viewport(vp);
			device->BindScissorRects(1, &sc, cmd);
			device->Draw(3, 0, cmd);
		};
		for (uint32_t lightIndex : vis.visibleLights)
		{
			const LightComponent& light = vis.scene->lights[lightIndex];
			if (light.IsInactive() || !light.IsCastingShadow() || light.IsStatic())
				continue;
			const wi::rectpacker::Rect& r = vis.visibleLightShadowRects[lightIndex];
			// GGMAX 3.30: a DIRTY local shadow is re-rendered this frame, so its rect must be cleared
			// first. Same predicate as the render loop below - see the note at gg_IsLocalShadowDirty.
			if (light.GetType() != LightComponent::DIRECTIONAL && localCachingActive
				&& !gg_IsLocalShadowDirty(vis.scene->lights.GetEntity(lightIndex)))
				continue; // cached and clean -> keep last frame's texels
			switch (light.GetType())
			{
			case LightComponent::DIRECTIONAL:
			{
				const uint32_t cc = std::min(uint(light.cascade_distances.size() + vis.scene->character_dedicated_shadows.size()), max_viewport_count);
				for (uint32_t c = 0; c < cc; ++c)
				{
					if (ggDelayedShadows && c < DelayedShadowCascadeState::MAX_CASCADES && !delayedShadowState.update[c])
						continue; // Phase 2: only skip cascade clears when the SUN's delayed path is active
					ggClearRect(r.x + (int)c * r.w, r.y, r.w, r.h);
				}
			}
			break;
			case LightComponent::POINT:
				// GGMAX (Lee 2026-12-04): one clear per cube face instead of one across the six-face strip - the
				// same split as the DX11 build's NVIDIA workaround (one ClearDepthStencilView per slice of a
				// six-slice cube view left stale depth on recent NVIDIA drivers). Same texels, six draws.
				for (int ggFace = 0; ggFace < 6; ++ggFace)
					ggClearRect(r.x + ggFace * r.w, r.y, r.w, r.h);
				break;
			default:
				ggClearRect(r.x, r.y, r.w, r.h);
				break;
			}
		}
		// GGMAX BR-0034: only while it rains - the rect is never reset when rain stops, and its stale area can now belong
		// to a light that stays cached for a long time (it would be wiped every frame and served lit).
		if (vis.scene->weather.rain_amount > 0)
		ggClearRect(vis.rain_blocker_shadow_rect.x, vis.rain_blocker_shadow_rect.y,
			vis.rain_blocker_shadow_rect.w, vis.rain_blocker_shadow_rect.h);
		device->EventEnd(cmd);
	}

	for (uint32_t lightIndex : vis.visibleLights)
	{
		const LightComponent& light = vis.scene->lights[lightIndex];
		if (light.IsInactive())
			continue;

		const wi::rectpacker::Rect& shadow_rect = vis.visibleLightShadowRects[lightIndex];
		// GG Phase 1: a local light denied a slot by the budget has rect.w==0 -> skip its per-frame
		// shadow render entirely (this is where the ~24ms is reaped). Directional is never capped.
		const bool shadow = light.IsCastingShadow() && !light.IsStatic()
			&& (!GG_LocalShadowBudgetActive() || light.GetType() == LightComponent::DIRECTIONAL || shadow_rect.w > 0);
		if (!shadow)
			continue;
		bool ggFillThis = ggFillAllFaces; // GGMAX BR-0034: render every face / no predication for this light
		if (light.GetType() != LightComponent::DIRECTIONAL)
		{
			// GGMAX 3.30: only refresh the lights a moving caster actually touched. Same predicate as
			// the clear pass above.
			if (localCachingActive && !gg_IsLocalShadowDirty(vis.scene->lights.GetEntity(lightIndex)))
				continue; // cached and clean -> reuse atlas texels via LOAD
			localShadowRenderedCount++;
			// GGMAX BR-0034: a caster-dirty light renders culled (remembered incomplete in the decision); the rest fill all faces
			ggFillThis = ggFillAllFaces && !(localCachingActive && gg_IsLocalShadowPartialOk(vis.scene->lights.GetEntity(lightIndex)));
			gg_localShadowRenderedTotal++; // GGMAX BR-0034 instrument
		}

		renderQueue.init();
		renderQueue_transparent.init();

		switch (light.GetType())
		{
		case LightComponent::DIRECTIONAL:
		{
			if (max_shadow_resolution_2D == 0 && light.forced_shadow_resolution < 0)
				break;

			const uint32_t cascade_count = std::min(uint(light.cascade_distances.size() + vis.scene->character_dedicated_shadows.size()), max_viewport_count);
			if (cascade_count == 0)
				break;

			Viewport* viewports = (Viewport*)alloca(sizeof(Viewport) * cascade_count);
			Rect* scissors = (Rect*)alloca(sizeof(Rect) * cascade_count);
			SHCAM* shcams = (SHCAM*)alloca(sizeof(SHCAM) * cascade_count);
			CreateDirLightShadowCams(light, *vis.camera, shcams, cascade_count, shadow_rect, vis.scene->character_dedicated_shadows.data(), vis.scene->character_dedicated_shadows.size());

			// GGMAX far-cascade caster cull (ported from the DX11 build): objects only shadow into the
			// near cascades. GGMAX 1.59: dedicated-aware — dedicated slots (raw indices < count) are
			// never culled (they exist to hold the character), and the sun-cascade thresholds are
			// offset past them instead of disabling the cull outright.
			const bool ggCullFarCascades = shadowFarCascadeCull;
			const uint32_t ggDedicatedCount = (uint32_t)vis.scene->character_dedicated_shadows.size();

			// GGMAX 2.28: per-frame caster count — the executed-check for gg_shadow_caster_extrude.
			gg_dbg_shadow_casters.store(0, std::memory_order_relaxed);
			const bool gg_capture = gg_dbg_sunshadow_capture == 1; // GGMAX 3.180 harness
			if (gg_capture) gg_dbg_sunshadow_list.clear();
			gg_dbg_shadow_fading.store(0, std::memory_order_relaxed);   // GGMAX 3.108
			gg_dbg_sun_lowres_bias_draws.store(0, std::memory_order_relaxed);   // GGMAX BR-0040

			for (size_t i = 0; i < vis.scene->aabb_objects.size(); ++i)
			{
				const AABB& aabb = vis.scene->aabb_objects[i];
				if (aabb.layerMask & vis.layerMask)
				{
					const ObjectComponent& object = vis.scene->objects[i];
					if (object.IsRenderable() && object.IsCastingShadow())
					{
						const float distanceSq = wi::math::DistanceSquared(EYE, object.center);
						if (distanceSq > sqr(object.draw_distance + object.radius)) // Note: here I use draw_distance instead of fadeDeistance because this doesn't account for impostor switch fade
							continue;

						// Determine which cascades the object is contained in:
						uint8_t camera_mask = 0;
						uint8_t shadow_lod = 0xFF;
						const bool gg_lod_override = gg_ShadowLODOverrideFor(shadow_lod_override, object); // GGMAX BR-0048
						for (uint32_t cascade = 0; cascade < cascade_count; ++cascade)
						{
							//GGMAX delayed cascades: no instances for skipped cascades
							if (ggDelayedShadows && cascade < DelayedShadowCascadeState::MAX_CASCADES && !delayedShadowState.update[cascade])
								continue;
							// GGMAX far-cascade caster cull (DX11 parity): keep object shadows out of the far cascades.
							// 1.59: thresholds apply to the SUN cascade index (raw slot minus dedicated count);
							// dedicated slots themselves are exempt.
							if (ggCullFarCascades && cascade >= ggDedicatedCount)
							{
								const uint32_t sun_cascade = cascade - ggDedicatedCount;
								if (sun_cascade >= 3)
									continue; // far cascades -> terrain-only shadows
								if (sun_cascade == 2)
								{
									const float sx = aabb._max.x - aabb._min.x;
									const float sy = aabb._max.y - aabb._min.y;
									const float sz = aabb._max.z - aabb._min.z;
									if (sx * sy < 38000.0f && sx * sz < 38000.0f && sy * sz < 38000.0f)
										continue; // 3rd cascade -> large objects only (~5m)
								}
							}
							if ((cascade < (cascade_count - object.cascadeMask)) && shcams[cascade].frustum.CheckBoxFast(aabb))
							{
								camera_mask |= 1 << cascade;
								if (gg_lod_override)
								{
									const uint8_t candidate_lod = (uint8_t)vis.scene->ComputeObjectLODForView(object, aabb, vis.scene->meshes[object.mesh_index], shcams[cascade].view_projection);
									shadow_lod = std::min(shadow_lod, candidate_lod);
								}
							}
						}
						if (camera_mask == 0)
							continue;

						// ★ GGMAX 3.108: an opted-in object (the tree pool) gets its REAL eye distance - the
						// same EYE-to-centre value the camera pass uses (DrawScene) - so RenderMeshes computes
						// the same dither = (distance - fadeDistance) / radius and the shadow dissolves in step
						// with the visible mesh (shadowPS_alphatest applies it). Stock passes 0: no fade, so
						// the shadow stayed solid until the hard cull above and then vanished in one frame -
						// a pine went from self-shadowed to fully lit as the camera backed away (report #5).
						// Every other object keeps 0 - nothing else changes.
						// ★ GGMAX 3.108b: a SHADOW-ONLY fade that starts nearer than the object's own
						// (gg_shadow_fade_start < fadeDistance - a Tree Shadow LOD Distance below the pool's
						// reach). RenderMeshes only knows fadeDistance, so the distance is SHIFTED by the
						// difference: its dither then reads (d - start) / radius, and the shadow dissolves over
						// [start, start + radius] while the tree itself stays. Lee: "when I set the distance
						// to 1000 I saw the shadow pop in, no fade transition was evident".
						float gg_shadowBatchDist = 0.0f;
						if (!gg_ShadowFadeBatchDistance(object, distanceSq, gg_shadowBatchDist))
							continue;   // fully dissolved: no batch, not a caster
						if (gg_shadowBatchDist > object.fadeDistance)
							gg_dbg_shadow_fading.fetch_add(1, std::memory_order_relaxed);

						// GGMAX 2.28: this object survived the cascade cull and WILL be drawn as a shadow
						// caster. Counted HERE (not at the loop top) so the number responds to
						// gg_shadow_caster_extrude — that is the whole point of the counter.
						gg_dbg_shadow_casters.fetch_add(1, std::memory_order_relaxed);
						if (gg_capture) gg_dbg_sunshadow_list.push_back({ (uint32_t)i, (uint32_t)camera_mask });

						RenderBatch batch;
						batch.Create(object.mesh_index, uint32_t(i), gg_shadowBatchDist, object.sort_bits, camera_mask, shadow_lod);

						const uint32_t filterMask = object.GetFilterMask();
						if (filterMask & FILTER_OPAQUE)
						{
							renderQueue.add(batch);
						}
						if ((filterMask & FILTER_TRANSPARENT) || (filterMask & FILTER_WATER))
						{
							if (gg_transparent_shadows)
							{
								renderQueue_transparent.add(batch);
								gg_dbg_transparent_shadow_batches.fetch_add(1, std::memory_order_relaxed); // GGMAX: is the transparent shadow atlas ever written?
							}
						}
					}
				}
			}

			if (!renderQueue.empty() || !renderQueue_transparent.empty())
			{
				for (uint32_t cascade = 0; cascade < cascade_count; ++cascade)
				{
					XMStoreFloat4x4(&cb.cameras[cascade].view_projection, shcams[cascade].view_projection);
					cb.cameras[cascade].output_index = cascade;
					for (int i = 0; i < arraysize(cb.cameras[cascade].frustum.planes); ++i)
					{
						cb.cameras[cascade].frustum.planes[i] = shcams[cascade].frustum.planes[i];
					}
					cb.cameras[cascade].options = SHADERCAMERA_OPTION_ORTHO;
					cb.cameras[cascade].forward.x = -light.direction.x;
					cb.cameras[cascade].forward.y = -light.direction.y;
					cb.cameras[cascade].forward.z = -light.direction.z;

					Viewport vp;
					vp.top_left_x = float(shadow_rect.x + cascade * shadow_rect.w);
					vp.top_left_y = float(shadow_rect.y);
					vp.width = float(shadow_rect.w);
					vp.height = float(shadow_rect.h);
					viewports[cascade] = vp; // instead of reference, copy it to be sure every member is initialized (alloca)
					scissors[cascade].from_viewport(vp);
				}

				device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);
				device->BindViewports(cascade_count, viewports, cmd);
				device->BindScissorRects(cascade_count, scissors, cmd);

				renderQueue.sort_opaque();
				renderQueue_transparent.sort_transparent();
				// GGMAX BR-0040: the sun's own resolution setting (not the packer-scaled rect, so a crowded atlas never
				// moves the 1024/2048 numbers) picks the slope bias - see SetUpStates
				gg_sun_shadow_bias_level = gg_SunShadowBiasLevel(light.forced_shadow_resolution >= 0 ? light.forced_shadow_resolution : max_shadow_resolution_2D);
				Frustum gg_frusta[16]; // GGMAX 3.180
				for (uint32_t c = 0; c < cascade_count && c < arraysize(gg_frusta); ++c) gg_frusta[c] = shcams[c].frustum;
				RenderMeshes(vis, renderQueue, RENDERPASS_SHADOW, FILTER_OPAQUE, cmd, 0, cascade_count, cascade_count <= arraysize(gg_frusta) ? gg_frusta : nullptr);
				RenderMeshes(vis, renderQueue_transparent, RENDERPASS_SHADOW, FILTER_TRANSPARENT | FILTER_WATER, cmd, 0, cascade_count);
				gg_sun_shadow_bias_level = 0;
			}
			if (gg_capture) gg_dbg_sunshadow_capture = 2;

			if (!vis.visibleHairs.empty())
			{
				cb.cameras[0].position = vis.camera->Eye;
				for (uint32_t cascade = 0; cascade < std::min(2u + (uint32_t)vis.scene->character_dedicated_shadows.size(), cascade_count); ++cascade)
				{
					//GGMAX delayed cascades: skipped cascades keep last frame's hair
					if (ggDelayedShadows && cascade < DelayedShadowCascadeState::MAX_CASCADES && !delayedShadowState.update[cascade])
						continue;
					XMStoreFloat4x4(&cb.cameras[0].view_projection, shcams[cascade].view_projection);
					cb.cameras[0].options = SHADERCAMERA_OPTION_ORTHO;
					if (cascade < vis.scene->character_dedicated_shadows.size())
					{
						// Note: this hack is to improve the look of dedicated character shadow cascade which otherwise has too sharp grass shadows and cascade transition becomes too obvious
						cb.cameras[0].options |= SHADERCAMERA_OPTION_DEDICATED_SHADOW_LODBIAS;
					}
					device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);

					Viewport vp;
					vp.top_left_x = float(shadow_rect.x + cascade * shadow_rect.w);
					vp.top_left_y = float(shadow_rect.y);
					vp.width = float(shadow_rect.w);
					vp.height = float(shadow_rect.h);
					device->BindViewports(1, &vp, cmd);

					Rect scissor;
					scissor.from_viewport(vp);
					device->BindScissorRects(1, &scissor, cmd);

					for (uint32_t hairIndex : vis.visibleHairs)
					{
						const HairParticleSystem& hair = vis.scene->hairs[hairIndex];
						if (!shcams[cascade].frustum.CheckBoxFast(hair.aabb))
							continue;
						Entity entity = vis.scene->hairs.GetEntity(hairIndex);
						const MaterialComponent* material = vis.scene->materials.GetComponent(entity);
						if (material != nullptr)
						{
							hair.Draw(*material, RENDERPASS_SHADOW, cmd);
						}
					}
				}
			}

			// Custom scene draw (terrain/trees/grass shadow maps):
			if (customDraw_ShadowMap)
			{
				for (uint32_t cascade = 0; cascade < cascade_count; ++cascade)
				{
					//GGMAX delayed cascades: skipped cascades keep last frame's terrain
					if (ggDelayedShadows && cascade < DelayedShadowCascadeState::MAX_CASCADES && !delayedShadowState.update[cascade])
						continue;
					XMStoreFloat4x4(&cb.cameras[0].view_projection, shcams[cascade].view_projection);
					cb.cameras[0].output_index = 0;
					cb.cameras[0].options = SHADERCAMERA_OPTION_ORTHO;
					for (int i = 0; i < arraysize(cb.cameras[0].frustum.planes); ++i)
					{
						cb.cameras[0].frustum.planes[i] = shcams[cascade].frustum.planes[i];
					}
					device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);

					Viewport vp;
					vp.top_left_x = float(shadow_rect.x + cascade * shadow_rect.w);
					vp.top_left_y = float(shadow_rect.y);
					vp.width = float(shadow_rect.w);
					vp.height = float(shadow_rect.h);
					device->BindViewports(1, &vp, cmd);

					Rect scissor;
					scissor.from_viewport(vp);
					device->BindScissorRects(1, &scissor, cmd);

					customDraw_ShadowMap(&shcams[cascade].frustum, cascade, cmd);
				}
			}
		}
		break;
		case LightComponent::SPOT:
		case LightComponent::RECTANGLE:
		{
			// GGMAX 2.07b: guard on the SPOT resolution knob, not the sun cascade one. Upstream
			// sizes spot rects from max_shadow_resolution_2D so its guard checked the same
			// variable; in GG the game feeds that from the SUN dropdown, so "Sun = Off" silently
			// stopped spot shadow RENDERING while the rect still packed (sampled as empty = lit).
			if (max_shadow_resolution_spot == 0 && light.forced_shadow_resolution < 0)
				break;

			if (gg_SpotRimRect(light, shadow_rect))
			{
				// GGMAX 2026-12-09 RIM (gg_spot_rim_shadow_deg): the five light-aligned maps of a wide spot, drawn in ONE instanced
				// multi-viewport pass like the point cube (every shadow VS already writes SV_ViewportArrayIndex; the sun cascades
				// use the same path on every GPU), so a caster seen by several maps is still one draw. Spot rules kept: the 1.5x
				// range caster sphere, the spot / Double-Sided slope levels, depth clip. Tiles: [centre N][+X N/2][-X N/2][+U N/2][-U N/2].
				SHCAM cameras[5];
				CreateSpotRimShadowCams(light, cameras);
				const int gg_N = shadow_rect.h;
				const int gg_half = gg_N / 2;
				Viewport vp[5];
				Rect scissors[5];
				Frustum frusta[5];
				uint32_t gg_camTile[5] = {};
				uint32_t camera_count = 0;
				for (uint32_t shcam = 0; shcam < 5; ++shcam)
				{
					vp[shcam].top_left_x = float(shadow_rect.x + (shcam == 0 ? 0 : gg_N + int(shcam - 1) * gg_half));
					vp[shcam].top_left_y = float(shadow_rect.y);
					vp[shcam].width = float(shcam == 0 ? gg_N : gg_half);
					vp[shcam].height = float(gg_N);
					scissors[shcam].from_viewport(vp[shcam]);
					if (ggFillThis || cam_frustum.Intersects(cameras[shcam].boundingfrustum)) // BR-0034: cached = all five
					{
						XMStoreFloat4x4(&cb.cameras[camera_count].view_projection, cameras[shcam].view_projection);
						cb.cameras[camera_count].output_index = shcam; // camera -> viewport (SV_ViewportArrayIndex)
						cb.cameras[camera_count].options = SHADERCAMERA_OPTION_NONE;
						for (int i = 0; i < arraysize(cb.cameras[camera_count].frustum.planes); ++i)
						{
							cb.cameras[camera_count].frustum.planes[i] = cameras[shcam].frustum.planes[i];
						}
						frusta[camera_count] = cameras[shcam].frustum;
						gg_camTile[camera_count] = shcam;
						camera_count++;
					}
				}
				if (camera_count == 0)
					break;

				const Sphere gg_spotCasterSphere(light.position, light.GetRange() * 1.5f);
				gg_dbg_spot_shadow_passes.fetch_add(1, std::memory_order_relaxed);
				for (size_t i = 0; i < vis.scene->aabb_objects.size(); ++i)
				{
					const AABB& aabb = vis.scene->aabb_objects[i];
					if (!(aabb.layerMask & vis.layerMask))
						continue;
					const ObjectComponent& object = vis.scene->objects[i];
					if (!object.IsRenderable() || !object.IsCastingShadow())
						continue;
					const float distanceSq = wi::math::DistanceSquared(EYE, object.center);
					if (distanceSq > sqr(object.draw_distance + object.radius)) // draw_distance: see the SPOT loop below
						continue;
					if (!gg_spotCasterSphere.intersects(aabb))
					{
						gg_dbg_spot_shadow_sphererejects.fetch_add(1, std::memory_order_relaxed);
						if (gg_spot_shadow_spherecull)
							continue;
					}

					uint8_t camera_mask = 0;
					uint8_t shadow_lod = 0xFF;
					for (uint32_t camera_index = 0; camera_index < camera_count; ++camera_index)
					{
						if (frusta[camera_index].CheckBoxFast(aabb))
						{
							camera_mask |= 1 << camera_index;
							if (shadow_lod_override)
							{
								const uint8_t candidate_lod = (uint8_t)vis.scene->ComputeObjectLODForView(object, aabb, vis.scene->meshes[object.mesh_index], cameras[gg_camTile[camera_index]].view_projection);
								shadow_lod = std::min(shadow_lod, candidate_lod);
							}
						}
					}
					if (camera_mask == 0)
						continue;

					float gg_shadowBatchDist = 0.0f; // GGMAX 3.108b: same shadow distance fade as the sun
					if (!gg_ShadowFadeBatchDistance(object, distanceSq, gg_shadowBatchDist))
						continue;

					RenderBatch batch;
					batch.Create(object.mesh_index, uint32_t(i), gg_shadowBatchDist, object.sort_bits, camera_mask, shadow_lod);

					const uint32_t filterMask = object.GetFilterMask();
					if (filterMask & FILTER_OPAQUE)
					{
						renderQueue.add(batch);
						gg_dbg_spot_shadow_casters.fetch_add(1, std::memory_order_relaxed);
					}
					if (((filterMask & FILTER_TRANSPARENT) || (filterMask & FILTER_WATER)) && gg_transparent_shadows)
					{
						renderQueue_transparent.add(batch);
						gg_dbg_transparent_shadow_batches.fetch_add(1, std::memory_order_relaxed);
						gg_dbg_spot_shadow_casters.fetch_add(1, std::memory_order_relaxed);
					}
				}

				if (predicationRequest && !ggFillThis && light.occlusionquery >= 0) // BR-0034: a cached map must be complete
				{
					device->PredicationBegin(&vis.scene->queryPredicationBuffer, (uint64_t)light.occlusionquery * sizeof(uint64_t), PredicationOp::EQUAL_ZERO, cmd);
				}

				if (!renderQueue.empty() || !renderQueue_transparent.empty())
				{
					device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);
					device->BindViewports(arraysize(vp), vp, cmd);
					device->BindScissorRects(arraysize(scissors), scissors, cmd);

					renderQueue.sort_opaque();
					renderQueue_transparent.sort_transparent();
					gg_shadow_local_clip = gg_local_shadow_depthclip; // GGMAX BR-0062: depth clip ON for local light shadows
					gg_shadow_force_doublesided = gg_light_doublesided_shadows && light.IsDoubleSidedShadow(); // per-light, opaque only
					if (gg_shadow_force_doublesided && !renderQueue.empty())
						gg_dbg_ds_shadow_passes.fetch_add(1, std::memory_order_relaxed);
					// the SPOT slope level (see the single-map draw below): the light's own Spotlight Bias, else the legacy rule
					gg_sun_shadow_bias_level = gg_LocalOpaqueShadowBiasLevel(light, gg_shadow_force_doublesided);
					gg_local_opaque_shadow_pass = true; // BR-0063: GG character casters keep DX11's -4
					RenderMeshes(vis, renderQueue, RENDERPASS_SHADOW, FILTER_OPAQUE, cmd, 0, camera_count, frusta); // GGMAX 3.180: + frusta
					gg_local_opaque_shadow_pass = false;
					gg_shadow_force_doublesided = false;
					gg_sun_shadow_bias_level = gg_spot_shadow_bias_level > 3 ? 3u : gg_spot_shadow_bias_level;
					RenderMeshes(vis, renderQueue_transparent, RENDERPASS_SHADOW, FILTER_TRANSPARENT | FILTER_WATER, cmd, 0, camera_count);
					gg_sun_shadow_bias_level = 0;
					gg_shadow_local_clip = false;
				}

				if (!vis.visibleHairs.empty())
				{
					cb.cameras[0].position = vis.camera->Eye;
					cb.cameras[0].output_index = 0;
					for (uint32_t gg_c = 0; gg_c < camera_count; ++gg_c) // only the maps the face loop kept (GGMAX 3.33 rule)
					{
						const uint32_t shcam = gg_camTile[gg_c];
						XMStoreFloat4x4(&cb.cameras[0].view_projection, cameras[shcam].view_projection);
						device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);
						device->BindViewports(1, &vp[shcam], cmd);
						device->BindScissorRects(1, &scissors[shcam], cmd);
						for (uint32_t hairIndex : vis.visibleHairs)
						{
							const HairParticleSystem& hair = vis.scene->hairs[hairIndex];
							if (!cameras[shcam].frustum.CheckBoxFast(hair.aabb))
								continue;
							Entity entity = vis.scene->hairs.GetEntity(hairIndex);
							const MaterialComponent* material = vis.scene->materials.GetComponent(entity);
							if (material != nullptr)
							{
								hair.Draw(*material, RENDERPASS_SHADOW, cmd);
							}
						}
					}
				}

				if (predicationRequest && !ggFillThis && light.occlusionquery >= 0)
				{
					device->PredicationEnd(cmd);
				}
				break;
			}

			SHCAM shcam;
			CreateSpotLightShadowCam(light, shcam);
			if (!ggFillThis && !cam_frustum.Intersects(shcam.boundingfrustum)) // BR-0034: cached = render even when unseen
				break;

			// GGMAX 2026-12-08 (Lee, DX11 parity): the DX11 fork culled SPOT shadow casters to a sphere of 1.5x the light's
			// range as well as its frustum (WICKEDREPO wiRenderer.cpp:7076-7083). The light adds nothing beyond its range, and
			// any blocker of a lit point lies on the segment light->point, i.e. inside the range sphere, so a caster whose box
			// misses the sphere cannot shadow anything (1.5x = DX11's margin). Frustum-only culling queued every caster in the
			// cone out to the far plane (= range), which for GG's wide spots (Spotlight Radius 170 = 85 deg half-angle) is
			// ~11x the range wide. SPOT only: DX11 had no rect light shadows, so RECTANGLE keeps the frustum-only loop.
			const bool gg_spotSphereCull = (light.type == LightComponent::SPOT);
			const Sphere gg_spotCasterSphere(light.position, light.GetRange() * 1.5f);
			if (gg_spotSphereCull)
				gg_dbg_spot_shadow_passes.fetch_add(1, std::memory_order_relaxed);

			for (size_t i = 0; i < vis.scene->aabb_objects.size(); ++i)
			{
				const AABB& aabb = vis.scene->aabb_objects[i];
				if ((aabb.layerMask & vis.layerMask) && shcam.frustum.CheckBoxFast(aabb))
				{
					const ObjectComponent& object = vis.scene->objects[i];
					if (object.IsRenderable() && object.IsCastingShadow())
					{
						const float distanceSq = wi::math::DistanceSquared(EYE, object.center);
						if (distanceSq > sqr(object.draw_distance + object.radius)) // Note: here I use draw_distance instead of fadeDeistance because this doesn't account for impostor switch fade
							continue;

						if (gg_spotSphereCull && !gg_spotCasterSphere.intersects(aabb))
						{
							gg_dbg_spot_shadow_sphererejects.fetch_add(1, std::memory_order_relaxed);
							if (gg_spot_shadow_spherecull)
								continue;
						}

						uint8_t shadow_lod = 0xFF;
						if (shadow_lod_override)
						{
							const uint8_t candidate_lod = (uint8_t)vis.scene->ComputeObjectLODForView(object, aabb, vis.scene->meshes[object.mesh_index], shcam.view_projection);
							shadow_lod = std::min(shadow_lod, candidate_lod);
						}

						// GGMAX 3.108b: same shadow distance fade as the sun (review: the tree cast flag now
						// reaches past the slider, and those trees must not cast solid into local lights)
						float gg_shadowBatchDist = 0.0f;
						if (!gg_ShadowFadeBatchDistance(object, distanceSq, gg_shadowBatchDist))
							continue;

						RenderBatch batch;
						batch.Create(object.mesh_index, uint32_t(i), gg_shadowBatchDist, object.sort_bits, 0xFF, shadow_lod);

						const uint32_t filterMask = object.GetFilterMask();
						if (filterMask & FILTER_OPAQUE)
						{
							renderQueue.add(batch);
							if (gg_spotSphereCull)
								gg_dbg_spot_shadow_casters.fetch_add(1, std::memory_order_relaxed);
						}
						if ((filterMask & FILTER_TRANSPARENT) || (filterMask & FILTER_WATER))
						{
							if (gg_transparent_shadows)
							{
								renderQueue_transparent.add(batch);
								gg_dbg_transparent_shadow_batches.fetch_add(1, std::memory_order_relaxed); // GGMAX: is the transparent shadow atlas ever written?
								if (gg_spotSphereCull)
									gg_dbg_spot_shadow_casters.fetch_add(1, std::memory_order_relaxed);
							}
						}
					}
				}
			}

			if (predicationRequest && !ggFillThis && light.occlusionquery >= 0) // BR-0034: a cached map must be complete
			{
				device->PredicationBegin(
					&vis.scene->queryPredicationBuffer,
					(uint64_t)light.occlusionquery * sizeof(uint64_t),
					PredicationOp::EQUAL_ZERO,
					cmd
				);
			}

			if (!renderQueue.empty() || !renderQueue_transparent.empty())
			{
				XMStoreFloat4x4(&cb.cameras[0].view_projection, shcam.view_projection);
				cb.cameras[0].output_index = 0;
				for (int i = 0; i < arraysize(cb.cameras[0].frustum.planes); ++i)
				{
					cb.cameras[0].frustum.planes[i] = shcam.frustum.planes[i];
				}
				device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);

				Viewport vp;
				vp.top_left_x = float(shadow_rect.x);
				vp.top_left_y = float(shadow_rect.y);
				vp.width = float(shadow_rect.w);
				vp.height = float(shadow_rect.h);
				device->BindViewports(1, &vp, cmd);

				Rect scissor;
				scissor.from_viewport(vp);
				device->BindScissorRects(1, &scissor, cmd);

				renderQueue.sort_opaque();
				renderQueue_transparent.sort_transparent();
				gg_shadow_local_clip = gg_local_shadow_depthclip; // GGMAX BR-0062: depth clip ON for local light shadows (DX11 parity)
				gg_shadow_force_doublesided = gg_light_doublesided_shadows && light.IsDoubleSidedShadow(); // GGMAX 2026-12-08: per-light, opaque only
				if (gg_shadow_force_doublesided && !renderQueue.empty())
					gg_dbg_ds_shadow_passes.fetch_add(1, std::memory_order_relaxed);
				// GGMAX 2026-12-09: the OPAQUE casters' slope twin = the light's own Spotlight Bias level (GG sets every placed light;
				// the Double-Sided flag then only means cull NONE), else the legacy rule: Double-Sided raises the A/B level to
				// gg_ds_shadow_bias_level (3 = -0.5). Transparent casters keep the A/B level (0 = stock -4, DX11).
				gg_sun_shadow_bias_level = gg_LocalOpaqueShadowBiasLevel(light, gg_shadow_force_doublesided);
				gg_local_opaque_shadow_pass = true; // BR-0063: GG character casters keep DX11's -4
				RenderMeshes(vis, renderQueue, RENDERPASS_SHADOW, FILTER_OPAQUE, cmd, 0, 1, &shcam.frustum); // GGMAX 3.180: + frustum
				gg_local_opaque_shadow_pass = false;
				gg_shadow_force_doublesided = false;
				gg_sun_shadow_bias_level = gg_spot_shadow_bias_level > 3 ? 3u : gg_spot_shadow_bias_level;
				RenderMeshes(vis, renderQueue_transparent, RENDERPASS_SHADOW, FILTER_TRANSPARENT | FILTER_WATER, cmd);
				gg_sun_shadow_bias_level = 0;
				gg_shadow_local_clip = false;
			}

			if (!vis.visibleHairs.empty())
			{
				cb.cameras[0].position = vis.camera->Eye;
				cb.cameras[0].options = SHADERCAMERA_OPTION_NONE;
				XMStoreFloat4x4(&cb.cameras[0].view_projection, shcam.view_projection);
				device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);

				Viewport vp;
				vp.top_left_x = float(shadow_rect.x);
				vp.top_left_y = float(shadow_rect.y);
				vp.width = float(shadow_rect.w);
				vp.height = float(shadow_rect.h);
				device->BindViewports(1, &vp, cmd);

				Rect scissor;
				scissor.from_viewport(vp);
				device->BindScissorRects(1, &scissor, cmd);

				for (uint32_t hairIndex : vis.visibleHairs)
				{
					const HairParticleSystem& hair = vis.scene->hairs[hairIndex];
					if (!shcam.frustum.CheckBoxFast(hair.aabb))
						continue;
					Entity entity = vis.scene->hairs.GetEntity(hairIndex);
					const MaterialComponent* material = vis.scene->materials.GetComponent(entity);
					if (material != nullptr)
					{
						hair.Draw(*material, RENDERPASS_SHADOW, cmd);
					}
				}
			}

			if (predicationRequest && !ggFillThis && light.occlusionquery >= 0) // BR-0034: a cached map must be complete
			{
				device->PredicationEnd(cmd);
			}
		}
		break;
		case LightComponent::POINT:
		{
			if (max_shadow_resolution_cube == 0 && light.forced_shadow_resolution < 0)
				break;

			Sphere boundingsphere(light.position, light.GetRange());

			const float zNearP = 0.1f;
			const float zFarP = std::max(1.0f, light.GetRange());
			SHCAM cameras[6];
			CreateCubemapCameras(light.position, zNearP, zFarP, cameras, arraysize(cameras));
			Viewport vp[arraysize(cameras)];
			Rect scissors[arraysize(cameras)];
			Frustum frusta[arraysize(cameras)];
			uint32_t camera_count = 0;

			for (uint32_t shcam = 0; shcam < arraysize(cameras); ++shcam)
			{
				// always set up viewport and scissor just to be safe, even if this one is skipped:
				vp[shcam].top_left_x = float(shadow_rect.x + shcam * shadow_rect.w);
				vp[shcam].top_left_y = float(shadow_rect.y);
				vp[shcam].width = float(shadow_rect.w);
				vp[shcam].height = float(shadow_rect.h);
				scissors[shcam].from_viewport(vp[shcam]);

				// Check if cubemap face frustum is visible from main camera, otherwise, it will be skipped:
				if (ggFillThis || cam_frustum.Intersects(cameras[shcam].boundingfrustum)) // BR-0034: cached = all 6 faces
				{
					XMStoreFloat4x4(&cb.cameras[camera_count].view_projection, cameras[shcam].view_projection);
					// We no longer have a straight mapping from camera to viewport:
					//	- there will be always 6 viewports
					//	- there will be only as many cameras, as many cubemap face frustums are visible from main camera
					//	- output_index is mapping camera to viewport, used by shader to output to SV_ViewportArrayIndex
					cb.cameras[camera_count].output_index = shcam;
					cb.cameras[camera_count].options = SHADERCAMERA_OPTION_NONE;
					for (int i = 0; i < arraysize(cb.cameras[camera_count].frustum.planes); ++i)
					{
						cb.cameras[camera_count].frustum.planes[i] = cameras[shcam].frustum.planes[i];
					}
					frusta[camera_count] = cameras[shcam].frustum;
					camera_count++;
				}
			}

			for (size_t i = 0; i < vis.scene->aabb_objects.size(); ++i)
			{
				const AABB& aabb = vis.scene->aabb_objects[i];
				if ((aabb.layerMask & vis.layerMask) && boundingsphere.intersects(aabb))
				{
					const ObjectComponent& object = vis.scene->objects[i];
					if (object.IsRenderable() && object.IsCastingShadow())
					{
						const float distanceSq = wi::math::DistanceSquared(EYE, object.center);
						if (distanceSq > sqr(object.draw_distance + object.radius)) // Note: here I use draw_distance instead of fadeDeistance because this doesn't account for impostor switch fade
							continue;

						// Check for each frustum, if object is visible from it:
						uint8_t camera_mask = 0;
						uint8_t shadow_lod = 0xFF;
						for (uint32_t camera_index = 0; camera_index < camera_count; ++camera_index)
						{
							if (frusta[camera_index].CheckBoxFast(aabb))
							{
								camera_mask |= 1 << camera_index;
								if (shadow_lod_override)
								{
									const uint8_t candidate_lod = (uint8_t)vis.scene->ComputeObjectLODForView(object, aabb, vis.scene->meshes[object.mesh_index], cameras[camera_index].view_projection);
									shadow_lod = std::min(shadow_lod, candidate_lod);
								}
							}
						}
						if (camera_mask == 0)
							continue;

						// GGMAX 3.108b: same shadow distance fade as the sun
						float gg_shadowBatchDist = 0.0f;
						if (!gg_ShadowFadeBatchDistance(object, distanceSq, gg_shadowBatchDist))
							continue;

						RenderBatch batch;
						batch.Create(object.mesh_index, uint32_t(i), gg_shadowBatchDist, object.sort_bits, camera_mask, shadow_lod);

						const uint32_t filterMask = object.GetFilterMask();
						if (filterMask & FILTER_OPAQUE)
						{
							renderQueue.add(batch);
						}
						if ((filterMask & FILTER_TRANSPARENT) || (filterMask & FILTER_WATER))
						{
							if (gg_transparent_shadows)
							{
								renderQueue_transparent.add(batch);
								gg_dbg_transparent_shadow_batches.fetch_add(1, std::memory_order_relaxed); // GGMAX: is the transparent shadow atlas ever written?
							}
						}
					}
				}
			}

			if (predicationRequest && !ggFillThis && light.occlusionquery >= 0) // BR-0034: a cached map must be complete
			{
				device->PredicationBegin(
					&vis.scene->queryPredicationBuffer,
					(uint64_t)light.occlusionquery * sizeof(uint64_t),
					PredicationOp::EQUAL_ZERO,
					cmd
				);
			}

			// ⚠ GGMAX 3.30a: was `|| renderQueue_transparent.empty()` - a missing '!'. Its two
			// siblings at the spot and directional cases both read `|| !renderQueue_transparent.empty()`.
			// A point light whose only casters are transparent therefore skipped its whole render block
			// while all six faces had already been cleared. Harmless while every frame full-cleared and
			// re-rendered everything; a permanent blank once slots are allowed to stay clean.
			if (!renderQueue.empty() || !renderQueue_transparent.empty())
			{
				device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);
				device->BindViewports(arraysize(vp), vp, cmd);
				device->BindScissorRects(arraysize(scissors), scissors, cmd);

				renderQueue.sort_opaque();
				renderQueue_transparent.sort_transparent();
				// GGMAX BR-0044: the BR-0040 low-resolution slope bias for POINT lights too. The -4 slope bias is counted in
				// cube-face texels, so at 128 it pushes casters twice as far (in world units) as at the default 256 - further
				// than a house wall is thick, and the light leaked through (Lee, SYNCRO-Light-Leak). Keep the 256 world size.
				// The level follows the face size ACTUALLY rendered (shadow_rect.h): the atlas shrinks a point light's cube by
				// its screen importance ('amount'), so a light across the room drew 64 or 32 texel faces at a 256 / 128 setting
				// (DX11's cube array always drew the full setting) - those were the worst leaks.
				gg_sun_shadow_bias_level = !gg_point_lowres_bias_enable ? 0u : gg_PointShadowBiasLevel(int(shadow_rect.h));
				gg_shadow_local_clip = gg_local_shadow_depthclip; // GGMAX BR-0062: depth clip ON for local light shadows (DX11 parity)
				gg_shadow_force_doublesided = gg_light_doublesided_shadows && light.IsDoubleSidedShadow(); // GGMAX 2026-12-08: per-light, opaque only
				if (gg_shadow_force_doublesided && !renderQueue.empty())
					gg_dbg_ds_shadow_passes.fetch_add(1, std::memory_order_relaxed);
				RenderMeshes(vis, renderQueue, RENDERPASS_SHADOW, FILTER_OPAQUE, cmd, 0, camera_count, frusta); // GGMAX 3.180: + frusta
				gg_shadow_force_doublesided = false;
				RenderMeshes(vis, renderQueue_transparent, RENDERPASS_SHADOW, FILTER_TRANSPARENT | FILTER_WATER, cmd, 0, camera_count);
				gg_sun_shadow_bias_level = 0;
				gg_shadow_local_clip = false;
			}

			if (!vis.visibleHairs.empty())
			{
				cb.cameras[0].position = vis.camera->Eye;
				for (uint32_t shcam = 0; shcam < arraysize(cameras); ++shcam)
				{
					// ★★★ GGMAX 3.33: skip cube faces the main camera cannot see.
					//
					// The mesh draws above are bounded by camera_count, which counts exactly the faces
					// whose frustum intersects the main camera. This loop was not, so grass was rendered
					// into faces nothing ever samples - twelve point lights times six faces times every
					// visible grass chunk. DX11 drew grass into no shadow map at all.
					//
					// ⚠ Bounding the loop by camera_count instead would be WRONG: cb.cameras[0..count) are
					// COMPACTED visible faces with an output_index remap, while this loop indexes the raw
					// SHCAM array and derives its viewport from shcam directly. It has to be the same
					// frustum TEST, not the same bound.
					if (!ggFillThis && !cam_frustum.Intersects(cameras[shcam].boundingfrustum)) // same test as the face loop
						continue;

					XMStoreFloat4x4(&cb.cameras[0].view_projection, cameras[shcam].view_projection);
					device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);

					Viewport vp;
					vp.top_left_x = float(shadow_rect.x + shcam * shadow_rect.w);
					vp.top_left_y = float(shadow_rect.y);
					vp.width = float(shadow_rect.w);
					vp.height = float(shadow_rect.h);
					device->BindViewports(1, &vp, cmd);

					Rect scissor;
					scissor.from_viewport(vp);
					device->BindScissorRects(1, &scissor, cmd);

					for (uint32_t hairIndex : vis.visibleHairs)
					{
						const HairParticleSystem& hair = vis.scene->hairs[hairIndex];
						if (!cameras[shcam].frustum.CheckBoxFast(hair.aabb))
							continue;
						Entity entity = vis.scene->hairs.GetEntity(hairIndex);
						const MaterialComponent* material = vis.scene->materials.GetComponent(entity);
						if (material != nullptr)
						{
							hair.Draw(*material, RENDERPASS_SHADOW, cmd);
						}
					}
				}
			}

			if (predicationRequest && !ggFillThis && light.occlusionquery >= 0) // BR-0034: a cached map must be complete
			{
				device->PredicationEnd(cmd);
			}

		}
		break;
		default:
			break;
		} // terminate switch
	}

	// Rain blocker:
	if (vis.scene->weather.rain_amount > 0)
	{
		SHCAM shcam;
		CreateDirLightShadowCams(vis.scene->rain_blocker_dummy_light, *vis.camera, &shcam, 1, vis.rain_blocker_shadow_rect);

		renderQueue.init();
		for (size_t i = 0; i < vis.scene->aabb_objects.size(); ++i)
		{
			const AABB& aabb = vis.scene->aabb_objects[i];
			if (aabb.layerMask & vis.layerMask)
			{
				const ObjectComponent& object = vis.scene->objects[i];
				if (object.IsRenderable())
				{
					uint8_t camera_mask = 0;
					if (shcam.frustum.CheckBoxFast(aabb))
					{
						camera_mask |= 1 << 0;
					}
					if (camera_mask == 0)
						continue;

					renderQueue.add(object.mesh_index, uint32_t(i), 0, object.sort_bits, camera_mask);
				}
			}
		}

		if (!renderQueue.empty())
		{
			device->EventBegin("Rain Blocker", cmd);
			const uint cascade = 0;
			XMStoreFloat4x4(&cb.cameras[cascade].view_projection, shcam.view_projection);
			cb.cameras[cascade].output_index = cascade;
			for (int i = 0; i < arraysize(cb.cameras[cascade].frustum.planes); ++i)
			{
				cb.cameras[cascade].frustum.planes[i] = shcam.frustum.planes[i];
			}

			Viewport vp;
			vp.top_left_x = float(vis.rain_blocker_shadow_rect.x + cascade * vis.rain_blocker_shadow_rect.w);
			vp.top_left_y = float(vis.rain_blocker_shadow_rect.y);
			vp.width = float(vis.rain_blocker_shadow_rect.w);
			vp.height = float(vis.rain_blocker_shadow_rect.h);

			device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);
			device->BindViewports(1, &vp, cmd);

			Rect scissor;
			scissor.from_viewport(vp);
			device->BindScissorRects(1, &scissor, cmd);

			renderQueue.sort_opaque();
			RenderMeshes(vis, renderQueue, RENDERPASS_RAINBLOCKER, FILTER_OBJECT_ALL, cmd, 0, 1);
			device->EventEnd(cmd);
		}
	}

	device->RenderPassEnd(cmd);

	wi::profiler::EndRange(range_gpu);
	wi::profiler::EndRange(range_cpu);
	device->EventEnd(cmd);
}

void DrawScene(
	const Visibility& vis,
	RENDERPASS renderPass,
	CommandList cmd,
	uint32_t flags
)
{
	// GGMAX BR-0056: a second-chance call draws only occlusion-culled meshes (predicated) - nothing else, and
	// nothing at all when the pass cannot run (see GG_OcclusionSecondChanceActive).
	const bool gg_second_chance = (flags & DRAWSCENE_GG_SECOND_CHANCE) != 0;
	if (gg_second_chance && (!(flags & DRAWSCENE_OCCLUSIONCULLING) || !GG_OcclusionSecondChanceActive(vis)))
	{
		return;
	}
	const bool opaque = flags & DRAWSCENE_OPAQUE;
	const bool transparent = flags & DRAWSCENE_TRANSPARENT;
	const bool hairparticle = !gg_second_chance && (flags & DRAWSCENE_HAIRPARTICLE);
	const bool impostor = !gg_second_chance && (flags & DRAWSCENE_IMPOSTOR);
	const bool occlusion = (flags & DRAWSCENE_OCCLUSIONCULLING) && (vis.flags & Visibility::ALLOW_OCCLUSION_CULLING) && GetOcclusionCullingEnabled();
	const bool ocean = !gg_second_chance && (flags & DRAWSCENE_OCEAN);
	const bool skip_planar_reflection_objects = flags & DRAWSCENE_SKIP_PLANAR_REFLECTION_OBJECTS;
	const bool foreground = flags & DRAWSCENE_FOREGROUND_ONLY;
	const bool maincamera = flags & DRAWSCENE_MAINCAMERA;

	device->EventBegin("DrawScene", cmd);
	device->BindShadingRate(ShadingRate::RATE_1X1, cmd);

	BindCommonResources(cmd);
	// GGMAX 3.121: a list with its own frame constants (the Object Library preview) ignores the level's
	// Object Detail Distance - see RenderMeshes, which skips the matching dither.
	const bool gg_no_fade = GG_HasFrameCBOverride(cmd);

	if (ocean && !skip_planar_reflection_objects && vis.scene->weather.IsOceanEnabled() && vis.scene->ocean.IsValid())
	{
		if (!occlusion || !vis.scene->ocean.IsOccluded())
		{
			vis.scene->ocean.Render(*vis.camera, cmd);
		}
	}

	uint32_t filterMask = 0;
	if (opaque)
	{
		filterMask |= FILTER_OPAQUE;
	}
	if (transparent)
	{
		filterMask |= FILTER_TRANSPARENT;
		filterMask |= FILTER_WATER;
	}

	if (IsWireRender())
	{
		filterMask = FILTER_ALL;
	}

	if (opaque || transparent)
	{
		renderQueue.init();
		for (uint32_t instanceIndex : vis.visibleObjects)
		{
			// GGMAX 2.32: fully-attributed queue-build tracer for the watched mesh. The 2.31
			// tracer proved the invisible pistol is in visibleObjects yet never reaches
			// batch_flush; this counts EVERY reject in the gap between the two, so the answer is
			// one row rather than a bisect. Zero cost when gg_dbg_watch_mesh is -1.
			const ObjectComponent& object = vis.scene->objects[instanceIndex];
			const bool ggQ = (gg_dbg_watch_mesh >= 0)
				&& ((int)object.mesh_index == gg_dbg_watch_mesh)
				&& (renderPass < RENDERPASS_COUNT);
			if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_SEEN].fetch_add(1, std::memory_order_relaxed);

			if (gg_second_chance)
			{
				// GGMAX BR-0056: the inverse - keep only what the regular call skipped as occluded, and only when this
				// frame issued it a query (RenderMeshes predicates its draw on that query's result).
				const Scene::OcclusionResult& gg_occ = vis.scene->occlusion_results_objects[instanceIndex];
				if (!gg_occ.IsOccluded() || gg_occ.occlusionQueries[vis.scene->queryheap_idx] < 0)
					continue;
			}
			else if (occlusion && vis.scene->occlusion_results_objects[instanceIndex].IsOccluded())
			{
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_OCCLUDED].fetch_add(1, std::memory_order_relaxed);
				continue;
			}

			if (!object.IsRenderable())
			{
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_NOTRENDERABLE].fetch_add(1, std::memory_order_relaxed);
				continue;
			}
			if (gg_wireframe_terrain_only && (flags & DRAWSCENE_WIREFRAME_OVERLAY) && (object.GetFilterMask() & FILTER_TERRAIN) == 0)
				continue; // GGMAX PROTOTYPE (BR-0009 round 7): terrain-only wireframe overlay
			if (foreground != object.IsForeground())
			{
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_FOREGROUND].fetch_add(1, std::memory_order_relaxed);
				continue;
			}
			if (maincamera && object.IsNotVisibleInMainCamera())
			{
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_NOTMAINCAM].fetch_add(1, std::memory_order_relaxed);
				continue;
			}
			if (skip_planar_reflection_objects && object.IsNotVisibleInReflections())
			{
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_NOREFLECT].fetch_add(1, std::memory_order_relaxed);
				continue;
			}
			// GGMAX BR-0028 follow-up (11-13): the Water Bake pre-draw of the transparents BELOW the water (clipped at the
			// surface by the camera clip plane) needs only objects that reach below it - an object wholly above the water
			// would be clipped away entirely, so it is not even queued. Per-call flag, so concurrent DrawScenes (planar
			// reflection, shadows) are untouched.
			if ((flags & DRAWSCENE_GG_BELOW_WATER) && instanceIndex < vis.scene->aabb_objects.size()
				&& vis.scene->aabb_objects[instanceIndex]._min.y > vis.scene->weather.oceanParameters.waterHeight)
			{
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_FILTER].fetch_add(1, std::memory_order_relaxed); // a per-pass filter reject
				continue;
			}
			if ((object.GetFilterMask() & filterMask) == 0)
			{
				// ⚠ Per-PASS filter: the object's mask is tested against the mask the CALLER asked
				// for, which differs per DrawScene call. An object can be FILTER_OPAQUE and still
				// be rejected here by a pass that asked for something else.
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_FILTER].fetch_add(1, std::memory_order_relaxed);
				continue;
			}

			const float distance = wi::math::Distance(vis.camera->Eye, object.center);
			if (!gg_no_fade && distance > object.fadeDistance + object.radius)	// GGMAX 3.121: see RenderMeshes
			{
				if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_FADE].fetch_add(1, std::memory_order_relaxed);
				continue;
			}

			if (ggQ) gg_dbg_watch_q[renderPass][GG_Q_ADDED].fetch_add(1, std::memory_order_relaxed);
			// GGMAX 3.159 (BR-0009 FPS): the planar-reflection passes (the only DrawScene callers that pass
			// SKIP_PLANAR_REFLECTION_OBJECTS - depth prepass and colour alike, so they agree) draw terrain chunks
			// gg_terrain_reflection_lod_offset LODs coarser than the main view. The reflection is frustum-culled only
			// and renders at a fraction of the screen, so the main-view LOD over-tessellates it. 0 = stock.
			uint8_t gg_lod_override = 0xFF;
			uint32_t gg_draw_mesh = object.mesh_index;
			if (skip_planar_reflection_objects && gg_reflection_plain_terrain > 0 && (object.GetFilterMask() & FILTER_TERRAIN)
				&& GG_PlainChunkMesh(*vis.scene, object, gg_draw_mesh)) // GGMAX 3.179
			{
				gg_lod_override = (uint8_t)std::min<uint32_t>(vis.scene->meshes[gg_draw_mesh].GetLODCount() - 1, uint32_t(gg_reflection_plain_terrain - 1));
			}
			else if (skip_planar_reflection_objects && gg_terrain_reflection_lod_offset > 0 && (object.GetFilterMask() & FILTER_TERRAIN))
			{
				const uint32_t gg_lc = vis.scene->meshes[object.mesh_index].GetLODCount();
				if (gg_lc > 1)
					gg_lod_override = (uint8_t)std::min<uint32_t>(gg_lc - 1, uint32_t(object.lod) + uint32_t(gg_terrain_reflection_lod_offset));
			}
			else if (skip_planar_reflection_objects && gg_reflection_object_lod_offset > 0) // GGMAX 3.179: the same for every other mesh
			{
				const uint32_t gg_lc = vis.scene->meshes[object.mesh_index].GetLODCount();
				if (gg_lc > 1)
					gg_lod_override = (uint8_t)std::min<uint32_t>(gg_lc - 1, uint32_t(object.lod) + uint32_t(gg_reflection_object_lod_offset));
			}
			renderQueue.add(gg_draw_mesh, instanceIndex, distance, object.sort_bits, 0xFF, gg_lod_override);
		}
		if (gg_second_chance && wi::scene::gg_occlusion_instrument)
		{
			wi::scene::gg_occlusion_second_chance_draws.fetch_add((uint32_t)renderQueue.size(), std::memory_order_relaxed); // GGMAX BR-0056 instrument
		}
		if (!renderQueue.empty())
		{
			if (transparent)
			{
				renderQueue.sort_transparent();
			}
			else
			{
				renderQueue.sort_opaque();
			}
			RenderMeshes(vis, renderQueue, renderPass, filterMask, cmd, flags, 1, &vis.frustum); // GGMAX 3.180: + the frustum
		}
	}

	if (impostor)
	{
		RenderImpostors(vis, renderPass, cmd);
	}

	if (hairparticle)
	{
		if (IsWireRender() || !transparent)
		{
			for (uint32_t hairIndex : vis.visibleHairs)
			{
				const wi::HairParticleSystem& hair = vis.scene->hairs[hairIndex];
				Entity entity = vis.scene->hairs.GetEntity(hairIndex);
				const MaterialComponent& material = *vis.scene->materials.GetComponent(entity);

				hair.Draw(material, renderPass, cmd);
			}
		}
	}

	device->BindShadingRate(ShadingRate::RATE_1X1, cmd);
	device->EventEnd(cmd);

}

void DrawDebugWorld(
	const Scene& scene,
	const CameraComponent& camera,
	const wi::Canvas& canvas,
	CommandList cmd
)
{
	static GPUBuffer wirecubeVB;
	static GPUBuffer wirecubeIB;
	if (!wirecubeVB.IsValid())
	{
		XMFLOAT4 min = XMFLOAT4(-1, -1, -1, 1);
		XMFLOAT4 max = XMFLOAT4(1, 1, 1, 1);

		XMFLOAT4 verts[] = {
			min,							XMFLOAT4(1,1,1,1),
			XMFLOAT4(min.x,max.y,min.z,1),	XMFLOAT4(1,1,1,1),
			XMFLOAT4(min.x,max.y,max.z,1),	XMFLOAT4(1,1,1,1),
			XMFLOAT4(min.x,min.y,max.z,1),	XMFLOAT4(1,1,1,1),
			XMFLOAT4(max.x,min.y,min.z,1),	XMFLOAT4(1,1,1,1),
			XMFLOAT4(max.x,max.y,min.z,1),	XMFLOAT4(1,1,1,1),
			max,							XMFLOAT4(1,1,1,1),
			XMFLOAT4(max.x,min.y,max.z,1),	XMFLOAT4(1,1,1,1),
		};

		GPUBufferDesc bd;
		bd.usage = Usage::DEFAULT;
		bd.size = sizeof(verts);
		bd.bind_flags = BindFlag::VERTEX_BUFFER;
		device->CreateBuffer(&bd, verts, &wirecubeVB);

		uint16_t indices[] = {
			0,1,1,2,0,3,0,4,1,5,4,5,
			5,6,4,7,2,6,3,7,2,3,6,7
		};

		bd.usage = Usage::DEFAULT;
		bd.size = sizeof(indices);
		bd.bind_flags = BindFlag::INDEX_BUFFER;
		device->CreateBuffer(&bd, indices, &wirecubeIB);
	}

	device->EventBegin("DrawDebugWorld", cmd);

	BindCommonResources(cmd);

	for (auto& x : renderableVoxelgrids)
	{
		x->debugdraw(camera.VP, cmd);
	}
	renderableVoxelgrids.clear();

	for (auto& x : renderablePathqueries)
	{
		x->debugdraw(camera.VP, cmd);
	}
	renderablePathqueries.clear();

	for (auto& x : renderableTrails)
	{
		x->Draw(camera, cmd);
	}
	renderableTrails.clear();

	if (debugCameras)
	{
		device->EventBegin("Debug Cameras", cmd);

		static GPUBuffer wirecamVB;
		static GPUBuffer wirecamIB;
		if (!wirecamVB.IsValid())
		{
			XMFLOAT4 verts[] = {
				XMFLOAT4(-0.1f,-0.1f,-1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(0.1f,-0.1f,-1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(0.1f,0.1f,-1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(-0.1f,0.1f,-1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(-1,-1,1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(1,-1,1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(1,1,1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(-1,1,1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(0,1.5f,1,1),	XMFLOAT4(1,1,1,1),
				XMFLOAT4(0,0,-1,1),	XMFLOAT4(1,1,1,1),
			};

			GPUBufferDesc bd;
			bd.usage = Usage::DEFAULT;
			bd.size = sizeof(verts);
			bd.bind_flags = BindFlag::VERTEX_BUFFER;
			device->CreateBuffer(&bd, verts, &wirecamVB);

			uint16_t indices[] = {
				0,1,1,2,0,3,0,4,1,5,4,5,
				5,6,4,7,2,6,3,7,2,3,6,7,
				6,8,7,8,
				0,2,1,3
			};

			bd.usage = Usage::DEFAULT;
			bd.size = sizeof(indices);
			bd.bind_flags = BindFlag::INDEX_BUFFER;
			device->CreateBuffer(&bd, indices, &wirecamIB);
		}

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE_DEPTH], cmd);

		const GPUBuffer* vbs[] = {
			&wirecamVB,
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, nullptr, cmd);
		device->BindIndexBuffer(&wirecamIB, IndexBufferFormat::UINT16, 0, cmd);

		MiscCB sb;
		sb.g_xColor = XMFLOAT4(1, 1, 1, 1);

		for (size_t i = 0; i < scene.cameras.GetCount(); ++i)
		{
			const CameraComponent& cam = scene.cameras[i];

			const float aspect = cam.width / cam.height;
			XMStoreFloat4x4(&sb.g_xTransform, XMMatrixScaling(aspect * 0.5f, 0.5f, 0.5f) * cam.GetInvView() * camera.GetViewProjection());

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			device->DrawIndexed(32, 0, 0, cmd);

			if (cam.aperture_size > 0)
			{
				// focal length line:
				RenderableLine linne;
				linne.color_start = linne.color_end = XMFLOAT4(1, 1, 1, 1);
				linne.start = cam.Eye;
				XMVECTOR L = cam.GetEye() + cam.GetAt() * cam.focal_length;
				XMStoreFloat3(&linne.end, L);
				DrawLine(linne);

				// aperture size/shape circle:
				int segmentcount = 36;
				for (int j = 0; j < segmentcount; ++j)
				{
					const float angle0 = float(j) / float(segmentcount) * XM_2PI;
					const float angle1 = float(j + 1) / float(segmentcount) * XM_2PI;
					linne.start = XMFLOAT3(std::sin(angle0), std::cos(angle0), 0);
					linne.end = XMFLOAT3(std::sin(angle1), std::cos(angle1), 0);
					XMVECTOR S = XMLoadFloat3(&linne.start);
					XMVECTOR E = XMLoadFloat3(&linne.end);
					XMMATRIX R = XMLoadFloat3x3(&cam.rotationMatrix);
					XMMATRIX APERTURE = R * XMMatrixScaling(cam.aperture_size * cam.aperture_shape.x, cam.aperture_size * cam.aperture_shape.y, cam.aperture_size);
					S = XMVector3TransformNormal(S, APERTURE);
					E = XMVector3TransformNormal(E, APERTURE);
					S += L;
					E += L;
					XMStoreFloat3(&linne.start, S);
					XMStoreFloat3(&linne.end, E);
					DrawLine(linne);
				}
			}
		}

		device->EventEnd(cmd);
	}

	if (GetToDrawDebugColliders())
	{
		const XMFLOAT4 colliderColor = wi::Color(88, 218, 83, 255);
		for (size_t i = 0; i < scene.colliders.GetCount(); ++i)
		{
			ColliderComponent& collider = scene.colliders[i];
			switch (collider.shape)
			{
			default:
			case ColliderComponent::Shape::Sphere:
				DrawSphere(collider.sphere, colliderColor, false);
				break;
			case ColliderComponent::Shape::Capsule:
				DrawCapsule(collider.capsule, colliderColor, false);
				break;
			case ColliderComponent::Shape::Plane:
				{
					RenderableLine line;
					line.color_start = colliderColor;
					line.color_end = colliderColor;
					XMMATRIX planeMatrix = XMMatrixInverse(nullptr, XMLoadFloat4x4(&collider.plane.projection));
					XMVECTOR P0 = XMVector3Transform(XMVectorSet(-1, 0, -1, 1), planeMatrix);
					XMVECTOR P1 = XMVector3Transform(XMVectorSet(1, 0, -1, 1), planeMatrix);
					XMVECTOR P2 = XMVector3Transform(XMVectorSet(1, 0, 1, 1), planeMatrix);
					XMVECTOR P3 = XMVector3Transform(XMVectorSet(-1, 0, 1, 1), planeMatrix);
					XMStoreFloat3(&line.start, P0);
					XMStoreFloat3(&line.end, P1);
					DrawLine(line, false);
					XMStoreFloat3(&line.start, P1);
					XMStoreFloat3(&line.end, P2);
					DrawLine(line, false);
					XMStoreFloat3(&line.start, P2);
					XMStoreFloat3(&line.end, P3);
					DrawLine(line, false);
					XMStoreFloat3(&line.start, P3);
					XMStoreFloat3(&line.end, P0);
					DrawLine(line, false);
					XMVECTOR O = XMLoadFloat3(&collider.plane.origin);
					XMVECTOR N = XMLoadFloat3(&collider.plane.normal);
					XMStoreFloat3(&line.start, O);
					XMStoreFloat3(&line.end, O + N);
					DrawLine(line, false);
				}
				break;
			}
		}
	}

	if (GetToDrawDebugSprings())
	{
		const XMFLOAT4 springDebugColor = wi::Color(255, 70, 165, 255);
		for (size_t i = 0; i < scene.springs.GetCount(); ++i)
		{
			Entity entity = scene.springs.GetEntity(i);
			const SpringComponent& spring = scene.springs[i];
			const TransformComponent* transform = scene.transforms.GetComponent(entity);
			if (transform != nullptr)
			{
				wi::renderer::RenderableLine line;
				line.start = transform->GetPosition();
				line.end = spring.currentTail;
				line.color_end = line.color_start = springDebugColor;
				wi::renderer::DrawLine(line, false);
			}
			wi::primitive::Sphere sphere;
			sphere.center = spring.currentTail;
			sphere.radius = spring.hitRadius;
			wi::renderer::DrawSphere(sphere, springDebugColor, false);
		}
	}

	if (debugPartitionTree)
	{
		device->EventBegin("DebugPartitionTree", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE_DEPTH], cmd);

		const GPUBuffer* vbs[] = {
			&wirecubeVB,
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, nullptr, cmd);
		device->BindIndexBuffer(&wirecubeIB, IndexBufferFormat::UINT16, 0, cmd);

		MiscCB sb;

		for (size_t i = 0; i < scene.aabb_objects.size(); ++i)
		{
			//const ObjectComponent& object = scene.objects[i];
			//const MeshComponent* mesh = scene.meshes.GetComponent(object.meshID);
			//if (mesh != nullptr && !mesh->bvh_leaf_aabbs.empty())
			//{
			//	const XMMATRIX objectMat = XMLoadFloat4x4(&scene.matrix_objects[i]);
			//	for (const AABB& aabb : mesh->bvh_leaf_aabbs)
			//	{
			//		XMStoreFloat4x4(&sb.g_xTransform, aabb.getAsBoxMatrix() * objectMat * camera.GetViewProjection());
			//		sb.g_xColor = XMFLOAT4(1, 1, 0, 1);

			//		device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			//		device->DrawIndexed(24, 0, 0, cmd);
			//	}
			//}

			const AABB& aabb = scene.aabb_objects[i];

			XMStoreFloat4x4(&sb.g_xTransform, aabb.getAsBoxMatrix()*camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(1, 0, 0, 1);

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			device->DrawIndexed(24, 0, 0, cmd);
		}

		for (size_t i = 0; i < scene.aabb_lights.size(); ++i)
		{
			const AABB& aabb = scene.aabb_lights[i];

			XMStoreFloat4x4(&sb.g_xTransform, aabb.getAsBoxMatrix()*camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(1, 1, 0, 1);

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			device->DrawIndexed(24, 0, 0, cmd);
		}

		for (size_t i = 0; i < scene.aabb_decals.size(); ++i)
		{
			const AABB& aabb = scene.aabb_decals[i];

			XMStoreFloat4x4(&sb.g_xTransform, aabb.getAsBoxMatrix()*camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(1, 0, 1, 1);

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			device->DrawIndexed(24, 0, 0, cmd);
		}

		for (size_t i = 0; i < scene.aabb_probes.size(); ++i)
		{
			const AABB& aabb = scene.aabb_probes[i];

			XMStoreFloat4x4(&sb.g_xTransform, aabb.getAsBoxMatrix()*camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(0, 1, 1, 1);

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			device->DrawIndexed(24, 0, 0, cmd);
		}

		device->EventEnd(cmd);
	}

	if (debugBoneLines)
	{
		device->EventBegin("DebugBoneLines", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_LINES], cmd);

		MiscCB sb;
		XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
		sb.g_xColor = XMFLOAT4(1, 1, 1, 1);
		device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

		for (size_t i = 0; i < scene.armatures.GetCount(); ++i)
		{
			const ArmatureComponent& armature = scene.armatures[i];

			if (armature.boneCollection.empty())
			{
				continue;
			}

			struct LineSegment
			{
				XMFLOAT4 a, colorA, b, colorB;
			};
			GraphicsDevice::GPUAllocation mem = device->AllocateGPU(sizeof(LineSegment) * armature.boneCollection.size(), cmd);

			int j = 0;
			for (Entity entity : armature.boneCollection)
			{
				if (!scene.transforms.Contains(entity))
					continue;
				const TransformComponent& transform = *scene.transforms.GetComponent(entity);
				XMVECTOR a = transform.GetPositionV();
				XMVECTOR b = a + XMVectorSet(0, 1, 0, 0);
				// Search for child to connect bone tip:
				bool child_found = false;
				for (Entity child : armature.boneCollection)
				{
					const HierarchyComponent* hierarchy = scene.hierarchy.GetComponent(child);
					if (hierarchy != nullptr && hierarchy->parentID == entity && scene.transforms.Contains(child))
					{
						const TransformComponent& child_transform = *scene.transforms.GetComponent(child);
						b = child_transform.GetPositionV();
						child_found = true;
						break;
					}
				}
				if (!child_found)
				{
					// No child, try to guess bone tip compared to parent (if it has parent):
					const HierarchyComponent* hierarchy = scene.hierarchy.GetComponent(entity);
					if (hierarchy != nullptr && scene.transforms.Contains(hierarchy->parentID))
					{
						const TransformComponent& parent_transform = *scene.transforms.GetComponent(hierarchy->parentID);
						XMVECTOR ab = a - parent_transform.GetPositionV();
						b = a + ab;
					}
				}

				LineSegment segment;
				XMStoreFloat4(&segment.a, a);
				XMStoreFloat4(&segment.b, b);
				segment.a.w = 1;
				segment.b.w = 1;
				segment.colorA = XMFLOAT4(1, 1, 1, 1);
				segment.colorB = XMFLOAT4(1, 0, 1, 1);

				memcpy((void*)((size_t)mem.data + j * sizeof(LineSegment)), &segment, sizeof(LineSegment));
				j++;
			}

			const GPUBuffer* vbs[] = {
				&mem.buffer
			};
			const uint32_t strides[] = {
				sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
			};
			const uint64_t offsets[] = {
				mem.offset,
			};
			device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

			device->Draw(2 * j, 0, cmd);

		}

		device->EventEnd(cmd);
	}

	if(
		!renderableTriangles_solid.empty() ||
		!renderableTriangles_wireframe.empty() ||
		!renderableTriangles_solid_depth.empty() ||
		!renderableTriangles_wireframe_depth.empty()
		)
	{
		device->EventBegin("Debug Triangles", cmd);

		auto draw_triangle = [&](wi::vector<RenderableTriangle>& dbg) {
			if (dbg.empty())
				return;
			MiscCB sb;
			XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(1, 1, 1, 1);
			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			struct Vertex
			{
				XMFLOAT4 position;
				XMFLOAT4 color;
			};
			GraphicsDevice::GPUAllocation mem = device->AllocateGPU(sizeof(Vertex) * dbg.size() * 3, cmd);

			int i = 0;
			for (auto& triangle : dbg)
			{
				Vertex vertices[3];
				vertices[0].position = XMFLOAT4(triangle.positionA.x, triangle.positionA.y, triangle.positionA.z, 1);
				vertices[0].color = triangle.colorA;
				vertices[1].position = XMFLOAT4(triangle.positionB.x, triangle.positionB.y, triangle.positionB.z, 1);
				vertices[1].color = triangle.colorB;
				vertices[2].position = XMFLOAT4(triangle.positionC.x, triangle.positionC.y, triangle.positionC.z, 1);
				vertices[2].color = triangle.colorC;

				memcpy((void*)((size_t)mem.data + i * sizeof(vertices)), vertices, sizeof(vertices));
				i++;
			}

			const GPUBuffer* vbs[] = {
				&mem.buffer,
			};
			const uint32_t strides[] = {
				sizeof(Vertex),
			};
			const uint64_t offsets[] = {
				mem.offset,
			};
			device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

			device->Draw(3 * i, 0, cmd);

			dbg.clear();
		};

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_TRIANGLE_SOLID], cmd);
		draw_triangle(renderableTriangles_solid);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_TRIANGLE_WIREFRAME], cmd);
		draw_triangle(renderableTriangles_wireframe);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_TRIANGLE_SOLID_DEPTH], cmd);
		draw_triangle(renderableTriangles_solid_depth);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_TRIANGLE_WIREFRAME_DEPTH], cmd);
		draw_triangle(renderableTriangles_wireframe_depth);

		device->EventEnd(cmd);
	}

	if(!renderableLines.empty() || !renderableLines_depth.empty())
	{
		device->EventBegin("Debug Lines - 3D", cmd);

		auto draw_line = [&](wi::vector<RenderableLine>& dbg) {
			if (dbg.empty())
				return;
			MiscCB sb;
			XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(1, 1, 1, 1);
			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			struct LineSegment
			{
				XMFLOAT4 a, colorA, b, colorB;
			};
			GraphicsDevice::GPUAllocation mem = device->AllocateGPU(sizeof(LineSegment) * dbg.size(), cmd);

			int i = 0;
			for (auto& line : dbg)
			{
				LineSegment segment;
				segment.a = XMFLOAT4(line.start.x, line.start.y, line.start.z, 1);
				segment.b = XMFLOAT4(line.end.x, line.end.y, line.end.z, 1);
				segment.colorA = line.color_start;
				segment.colorB = line.color_end;

				memcpy((void*)((size_t)mem.data + i * sizeof(LineSegment)), &segment, sizeof(LineSegment));
				i++;
			}

			const GPUBuffer* vbs[] = {
				&mem.buffer,
			};
			const uint32_t strides[] = {
				sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
			};
			const uint64_t offsets[] = {
				mem.offset,
			};
			device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

			device->Draw(2 * i, 0, cmd);

			dbg.clear();
		};

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_LINES], cmd);
		draw_line(renderableLines);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_LINES_DEPTH], cmd);
		draw_line(renderableLines_depth);

		device->EventEnd(cmd);
	}

	// GPU-generated indirect debug lines:
	{
		device->EventBegin("Indirect Debug Lines - 3D", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_LINES], cmd);

		MiscCB sb;
		XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
		sb.g_xColor = XMFLOAT4(1, 1, 1, 1);
		device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

		const GPUBuffer* vbs[] = {
			&buffers[BUFFERTYPE_INDIRECT_DEBUG_1],
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		const uint64_t offsets[] = {
			sizeof(IndirectDrawArgsInstanced),
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

		device->DrawInstancedIndirect(&buffers[BUFFERTYPE_INDIRECT_DEBUG_1], 0, cmd);

		device->EventEnd(cmd);
	}

	if (!renderableLines2D.empty())
	{
		device->EventBegin("Debug Lines - 2D", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_LINES], cmd);

		MiscCB sb;
		XMStoreFloat4x4(&sb.g_xTransform, canvas.GetProjection());
		sb.g_xColor = XMFLOAT4(1, 1, 1, 1);
		device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

		struct LineSegment
		{
			XMFLOAT4 a, colorA, b, colorB;
		};
		GraphicsDevice::GPUAllocation mem = device->AllocateGPU(sizeof(LineSegment) * renderableLines2D.size(), cmd);

		int i = 0;
		for (auto& line : renderableLines2D)
		{
			LineSegment segment;
			segment.a = XMFLOAT4(line.start.x, line.start.y, 0, 1);
			segment.b = XMFLOAT4(line.end.x, line.end.y, 0, 1);
			segment.colorA = line.color_start;
			segment.colorB = line.color_end;

			memcpy((void*)((size_t)mem.data + i * sizeof(LineSegment)), &segment, sizeof(LineSegment));
			i++;
		}

		const GPUBuffer* vbs[] = {
			&mem.buffer,
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		const uint64_t offsets[] = {
			mem.offset,
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

		device->Draw(2 * i, 0, cmd);

		renderableLines2D.clear();

		device->EventEnd(cmd);
	}

	if(!renderablePoints.empty() || !renderablePoints_depth.empty())
	{
		device->EventBegin("Debug Points", cmd);

		auto draw_point = [&](wi::vector<RenderablePoint>& dbg) {
			if (dbg.empty())
				return;
			MiscCB sb;
			XMStoreFloat4x4(&sb.g_xTransform, camera.GetProjection()); // only projection, we will expand in view space on CPU below to be camera facing!
			sb.g_xColor = XMFLOAT4(1, 1, 1, 1);
			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			// Will generate 2 line segments for each point forming a cross section:
			struct LineSegment
			{
				XMFLOAT4 a, colorA, b, colorB;
			};
			GraphicsDevice::GPUAllocation mem = device->AllocateGPU(sizeof(LineSegment) * dbg.size() * 2, cmd);

			XMMATRIX V = camera.GetView();

			int i = 0;
			for (auto& point : dbg)
			{
				LineSegment segment;
				segment.colorA = segment.colorB = point.color;

				// the cross section will be transformed to view space and expanded here:
				XMVECTOR _c = XMLoadFloat3(&point.position);
				_c = XMVector3Transform(_c, V);

				XMVECTOR _a = _c + XMVectorSet(-1, -1, 0, 0) * point.size;
				XMVECTOR _b = _c + XMVectorSet(1, 1, 0, 0) * point.size;
				XMStoreFloat4(&segment.a, _a);
				XMStoreFloat4(&segment.b, _b);
				memcpy((void*)((size_t)mem.data + i * sizeof(LineSegment)), &segment, sizeof(LineSegment));
				i++;

				_a = _c + XMVectorSet(-1, 1, 0, 0) * point.size;
				_b = _c + XMVectorSet(1, -1, 0, 0) * point.size;
				XMStoreFloat4(&segment.a, _a);
				XMStoreFloat4(&segment.b, _b);
				memcpy((void*)((size_t)mem.data + i * sizeof(LineSegment)), &segment, sizeof(LineSegment));
				i++;
			}

			const GPUBuffer* vbs[] = {
				&mem.buffer,
			};
			const uint32_t strides[] = {
				sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
			};
			const uint64_t offsets[] = {
				mem.offset,
			};
			device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

			device->Draw(2 * i, 0, cmd);

			dbg.clear();
		};

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_LINES], cmd);
		draw_point(renderablePoints);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_LINES_DEPTH], cmd);
		draw_point(renderablePoints_depth);

		device->EventEnd(cmd);
	}

	if(!renderableBoxes.empty() || !renderableBoxes_depth.empty())
	{
		device->EventBegin("Debug Boxes", cmd);

		const GPUBuffer* vbs[] = {
			&wirecubeVB,
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, nullptr, cmd);
		device->BindIndexBuffer(&wirecubeIB, IndexBufferFormat::UINT16, 0, cmd);

		auto draw_box = [&](wi::vector<std::pair<XMFLOAT4X4, XMFLOAT4>>& dbg) {
			if (dbg.empty())
				return;

			MiscCB sb;

			for (auto& x : dbg)
			{
				XMStoreFloat4x4(&sb.g_xTransform, XMLoadFloat4x4(&x.first) * camera.GetViewProjection());
				sb.g_xColor = x.second;

				device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

				device->DrawIndexed(24, 0, 0, cmd);
			}
			dbg.clear();
		};

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE], cmd);
		draw_box(renderableBoxes);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE_DEPTH], cmd);
		draw_box(renderableBoxes_depth);

		device->EventEnd(cmd);
	}

	if (!renderableSpheres.empty() || !renderableSpheres_depth.empty())
	{
		device->EventBegin("Debug Spheres", cmd);

		static GPUBuffer wiresphereVB;
		static GPUBuffer wiresphereIB;
		if (!wiresphereVB.IsValid())
		{
			struct Vertex
			{
				XMFLOAT4 position;
				XMFLOAT4 color;
			};
			wi::vector<Vertex> vertices;

			const int segmentcount = 36;
			Vertex vert;
			vert.color = XMFLOAT4(1, 1, 1, 1);

			// XY
			for (int i = 0; i <= segmentcount; ++i)
			{
				const float angle0 = (float)i / (float)segmentcount * XM_2PI;
				vert.position = XMFLOAT4(sinf(angle0), cosf(angle0), 0, 1);
				vertices.push_back(vert);
			}
			// XZ
			for (int i = 0; i <= segmentcount; ++i)
			{
				const float angle0 = (float)i / (float)segmentcount * XM_2PI;
				vert.position = XMFLOAT4(sinf(angle0), 0, cosf(angle0), 1);
				vertices.push_back(vert);
			}
			// YZ
			for (int i = 0; i <= segmentcount; ++i)
			{
				const float angle0 = (float)i / (float)segmentcount * XM_2PI;
				vert.position = XMFLOAT4(0, sinf(angle0), cosf(angle0), 1);
				vertices.push_back(vert);
			}

			GPUBufferDesc bd;
			bd.usage = Usage::DEFAULT;
			bd.size = vertices.size() * sizeof(Vertex);
			bd.bind_flags = BindFlag::VERTEX_BUFFER;
			device->CreateBuffer(&bd, vertices.data(), &wiresphereVB);

			wi::vector<uint16_t> indices;
			for (int i = 0; i < segmentcount; ++i)
			{
				indices.push_back(uint16_t(i));
				indices.push_back(uint16_t(i + 1));
			}
			for (int i = 0; i < segmentcount; ++i)
			{
				indices.push_back(uint16_t(i + segmentcount + 1));
				indices.push_back(uint16_t(i + segmentcount + 1 + 1));
			}
			for (int i = 0; i < segmentcount; ++i)
			{
				indices.push_back(uint16_t(i + (segmentcount + 1) * 2));
				indices.push_back(uint16_t(i + (segmentcount + 1) * 2 + 1));
			}

			bd.usage = Usage::DEFAULT;
			bd.size = indices.size() * sizeof(uint16_t);
			bd.bind_flags = BindFlag::INDEX_BUFFER;
			device->CreateBuffer(&bd, indices.data(), &wiresphereIB);
		}

		const GPUBuffer* vbs[] = {
			&wiresphereVB,
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, nullptr, cmd);
		device->BindIndexBuffer(&wiresphereIB, IndexBufferFormat::UINT16, 0, cmd);

		auto draw_sphere = [&](wi::vector<std::pair<Sphere, XMFLOAT4>>& dbg) {
			if (dbg.empty())
				return;

			MiscCB sb;
			for (auto& x : dbg)
			{
				const Sphere& sphere = x.first;
				XMStoreFloat4x4(&sb.g_xTransform,
					XMMatrixScaling(sphere.radius, sphere.radius, sphere.radius) *
					XMMatrixTranslation(sphere.center.x, sphere.center.y, sphere.center.z) *
					camera.GetViewProjection()
				);
				sb.g_xColor = x.second;

				device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

				device->DrawIndexed((uint32_t)(wiresphereIB.GetDesc().size / sizeof(uint16_t)), 0, 0, cmd);
			}
			dbg.clear();
		};

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE], cmd);
		draw_sphere(renderableSpheres);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE_DEPTH], cmd);
		draw_sphere(renderableSpheres_depth);

		device->EventEnd(cmd);
	}

	if (!renderableCapsules.empty() || !renderableCapsules_depth.empty())
	{
		device->EventBegin("Debug Capsules", cmd);

		auto draw_capsule = [&](wi::vector<std::pair<Capsule, XMFLOAT4>>& dbg) {
			if (dbg.empty())
				return;
			MiscCB sb;
			XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(1, 1, 1, 1);
			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			const int segmentcount = 18 + 1 + 18 + 1;
			const int linecount = (int)dbg.size() * segmentcount;

			struct LineSegment
			{
				XMFLOAT4 a, colorA, b, colorB;
			};
			GraphicsDevice::GPUAllocation mem = device->AllocateGPU(sizeof(LineSegment) * (size_t)linecount, cmd);

			XMVECTOR Eye = camera.GetEye();
			XMVECTOR Unit = XMVectorSet(0, 1, 0, 0);

			LineSegment* linearray = (LineSegment*)mem.data;
			int j = 0;
			for (auto& it : dbg)
			{
				const Capsule& capsule = it.first;
				const float radius = capsule.radius;

				XMVECTOR Base = XMLoadFloat3(&capsule.base);
				XMVECTOR Tip = XMLoadFloat3(&capsule.tip);
				XMVECTOR Radius = XMVectorReplicate(capsule.radius);
				XMVECTOR Normal = XMVector3Normalize(Tip - Base);
				XMVECTOR Tangent = XMVector3Normalize(XMVector3Cross(Normal, Base - Eye));
				XMVECTOR Binormal = XMVector3Normalize(XMVector3Cross(Tangent, Normal));
				XMVECTOR LineEndOffset = Normal * Radius;
				XMVECTOR A = Base + LineEndOffset;
				XMVECTOR B = Tip - LineEndOffset;
				XMVECTOR AB = Unit * XMVector3Length(B - A);
				XMMATRIX M = { Tangent,Normal,Binormal,XMVectorSetW(A, 1) };

				for (int i = 0; i < segmentcount; i += 1)
				{
					const float angle0 = XM_PIDIV2 + (float)i / (float)segmentcount * XM_2PI;
					const float angle1 = XM_PIDIV2 + (float)(i + 1) / (float)segmentcount * XM_2PI;
					XMVECTOR a, b;
					if (i < 18)
					{

						a = XMVectorSet(sinf(angle0) * radius, cosf(angle0) * radius, 0, 1);
						b = XMVectorSet(sinf(angle1) * radius, cosf(angle1) * radius, 0, 1);
					}
					else if (i == 18)
					{
						a = XMVectorSet(sinf(angle0) * radius, cosf(angle0) * radius, 0, 1);
						b = AB + XMVectorSet(sinf(angle1) * radius, cosf(angle1) * radius, 0, 1);
					}
					else if (i > 18 && i < 18 + 1 + 18)
					{
						a = AB + XMVectorSet(sinf(angle0) * radius, cosf(angle0) * radius, 0, 1);
						b = AB + XMVectorSet(sinf(angle1) * radius, cosf(angle1) * radius, 0, 1);
					}
					else
					{
						a = AB + XMVectorSet(sinf(angle0) * radius, cosf(angle0) * radius, 0, 1);
						b = XMVectorSet(sinf(angle1) * radius, cosf(angle1) * radius, 0, 1);
					}
					a = XMVector3Transform(a, M);
					b = XMVector3Transform(b, M);
					LineSegment line;
					XMStoreFloat4(&line.a, a);
					XMStoreFloat4(&line.b, b);
					line.colorA = line.colorB = it.second;
					std::memcpy(linearray + j, &line, sizeof(line));
					j++;
				}

			}

			const GPUBuffer* vbs[] = {
				&mem.buffer,
			};
			const uint32_t strides[] = {
				sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
			};
			const uint64_t offsets[] = {
				mem.offset,
			};
			device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, offsets, cmd);

			device->Draw(linecount * 2, 0, cmd);

			dbg.clear();
		};

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE], cmd);
		draw_capsule(renderableCapsules);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE_DEPTH], cmd);
		draw_capsule(renderableCapsules_depth);

		device->EventEnd(cmd);
	}

	// GGMAX 2.89 (#157): probeview forces the inspection sphere on by itself, so the mode can be
	// driven purely from the harness/ini without a probe marker picked in the editor.
	extern int gg_probeview_mode;
	extern float gg_probeview_mip;
	if (debugEnvProbes || gg_probeview_mode > 0)
	{
		device->EventBegin("Debug EnvProbes", cmd);

		BindCameraCB(camera, camera, camera, cmd);

		// Envmap spheres:

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_ENVPROBE], cmd);

		// GGMAX 2.75 (#155): game-adjustable sphere size so a picked probe marker gets an
		// accurate mirror preview at the size of the legacy %probe marker ball.
		// GGMAX 2.76 (#158): ...and only for the probe the game asked for. Stock draws one
		// sphere per probe in the scene; at the stock unit scale those were invisible specks,
		// but marker-sized they made EVERY probe in the level swell when one was picked.
		extern float gg_debugprobe_sphere_scale;
		extern float gg_debugprobe_focus_x;
		extern float gg_debugprobe_focus_y;
		extern float gg_debugprobe_focus_z;
		extern float gg_debugprobe_focus_radius;
		const float dbgscale = gg_debugprobe_sphere_scale;

		// When focused, exactly ONE sphere draws: the probe NEAREST the focus point (a plain
		// radius test is not enough — two markers can sit closer to each other than any sane
		// tolerance; Lee's test level has a pair 63 units apart). Nothing draws if no probe is
		// inside the radius, which is the honest answer when the marker holds no pool slot.
		int focusbest = -1;
		if (gg_debugprobe_focus_radius > 0.0f)
		{
			float bestd2 = gg_debugprobe_focus_radius * gg_debugprobe_focus_radius;
			for (size_t i = 0; i < scene.probes.GetCount(); ++i)
			{
				const XMFLOAT3& pp = scene.probes[i].position;
				const float fdx = pp.x - gg_debugprobe_focus_x;
				const float fdy = pp.y - gg_debugprobe_focus_y;
				const float fdz = pp.z - gg_debugprobe_focus_z;
				const float d2 = fdx * fdx + fdy * fdy + fdz * fdz;
				if (d2 <= bestd2)
				{
					bestd2 = d2;
					focusbest = (int)i;
				}
			}
		}

		MiscCB sb;
		sb.g_xColor = XMFLOAT4(0, 0, 0, 0); // GGMAX 2.89: .x = the mip cubeMapPS samples (0 = stock)

		if (gg_probeview_mode > 0)
		{
			// GGMAX 2.89 (#157): PROBE INSPECTION MODE — exactly ONE sphere, and the caller
			// chooses which cube it mirrors. This is the like-for-like rig the circle hunt
			// never had: same ball, same pose, same camera, same shader; the ONLY thing that
			// changes between shots is the cube (global vs local) or the mip.
			// Where to put the one sphere. Preference order, best answer first:
			//   1. the probe the game has focused (a picked marker) — the sphere lands exactly
			//      on the ball being inspected, which is the whole point of the mode;
			//   2. no pick, but the scene has pool probes — use the one nearest the camera, so
			//      it still lands on a real marker rather than floating in the user's face;
			//   3. nothing to stand on — hover it in front of the camera so the mode is never
			//      simply invisible. 4x the radius so it reads as a ball in the view (a closer
			//      placement subtends ~80 degrees and swallows the whole frame).
			int placeat = focusbest;
			if (placeat < 0)
			{
				float bestd2 = FLT_MAX;
				for (size_t i = 1; i < scene.probes.GetCount(); ++i)
				{
					if (!scene.probes[i].texture.IsValid()) continue;
					const XMFLOAT3& pp = scene.probes[i].position;
					const float ddx = pp.x - camera.Eye.x;
					const float ddy = pp.y - camera.Eye.y;
					const float ddz = pp.z - camera.Eye.z;
					const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
					// ignore the parked pool slots, which sit tens of thousands of units away
					if (d2 < bestd2 && d2 < (20000.0f * 20000.0f)) { bestd2 = d2; placeat = (int)i; }
				}
			}
			XMFLOAT3 ballpos;
			if (placeat >= 0)
			{
				ballpos = scene.probes[placeat].position;
			}
			else
			{
				XMVECTOR eye = XMLoadFloat3(&camera.Eye);
				XMVECTOR at = XMVector3Normalize(XMLoadFloat3(&camera.At));
				XMStoreFloat3(&ballpos, XMVectorAdd(eye, XMVectorScale(at, dbgscale * 4.0f)));
			}

			// mode 1 = the GLOBAL cube: probes[0].texture is literally what every shader reads
			// as GetScene().globalprobe (wiScene.cpp:1007). mode 2 = the local cube belonging
			// to the probe we are standing on, falling back to the global if there is none.
			int cubeindex = -1;
			if (scene.probes.GetCount() > 0)
			{
				cubeindex = (gg_probeview_mode == 1 || placeat < 0) ? 0 : placeat;
			}

			if (cubeindex >= 0 && scene.probes[cubeindex].texture.IsValid())
			{
				sb.g_xColor.x = gg_probeview_mip;
				XMStoreFloat4x4(&sb.g_xTransform, XMMatrixScaling(dbgscale, dbgscale, dbgscale) * XMMatrixTranslationFromVector(XMLoadFloat3(&ballpos)));
				device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

				device->BindResource(&scene.probes[cubeindex].texture, 0, cmd);

				device->Draw(vertexCount_uvsphere, 0, cmd);
			}
		}
		else
		{
			for (size_t i = 0; i < scene.probes.GetCount(); ++i)
			{
				const EnvironmentProbeComponent& probe = scene.probes[i];

				if (gg_debugprobe_focus_radius > 0.0f && (int)i != focusbest)
					continue;

				XMStoreFloat4x4(&sb.g_xTransform, XMMatrixScaling(dbgscale, dbgscale, dbgscale) * XMMatrixTranslationFromVector(XMLoadFloat3(&probe.position)));
				device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

				device->BindResource(&probe.texture, 0, cmd);

				device->Draw(vertexCount_uvsphere, 0, cmd);
			}
		}


		// Local proxy boxes:

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE_DEPTH], cmd);

		const GPUBuffer* vbs[] = {
			&wirecubeVB,
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, nullptr, cmd);
		device->BindIndexBuffer(&wirecubeIB, IndexBufferFormat::UINT16, 0, cmd);

		uint32_t ggBoxesDrawn = 0, ggBoxesGlobal = 0; // GGMAX (BR-0052 review): instrument
		for (size_t i = 0; i < scene.probes.GetCount(); ++i)
		{
			const EnvironmentProbeComponent& probe = scene.probes[i];
			Entity entity = scene.probes.GetEntity(i);

			if (!scene.transforms.Contains(entity))
			{
				continue;
			}
			// GGMAX (BR-0052 review, Lee 2026-11-25): hide the GLOBAL probe's box, as the DX11 fork does under GGREDUCED
			// ("hide extremely large ones - the global env probe"). GG's global probe is scaled 50000, so its range
			// (RunProbeUpdateSystem: max scale x 2) is 100000; local probe boxes still draw.
			if (probe.range >= 100000.0f)
			{
				ggBoxesGlobal++;
				continue;
			}

			const TransformComponent& transform = *scene.transforms.GetComponent(entity);

			XMStoreFloat4x4(&sb.g_xTransform, XMLoadFloat4x4(&transform.world)*camera.GetViewProjection());
			sb.g_xColor = float4(0, 1, 1, 1);

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			device->DrawIndexed(24, 0, 0, cmd);
			ggBoxesDrawn++;
		}
		gg_dbg_probe_boxes_drawn = ggBoxesDrawn;
		gg_dbg_probe_boxes_global_skipped = ggBoxesGlobal;

		device->EventEnd(cmd);
	}


	if (GetDDGIDebugEnabled() && scene.ddgi.probe_buffer.IsValid())
	{
		device->EventBegin("Debug DDGI", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_DDGI], cmd);
		device->DrawInstanced(2880, scene.shaderscene.ddgi.probe_count, 0, 0, cmd); // uv-sphere

		device->EventEnd(cmd);
	}


	if (gridHelper)
	{
		device->EventBegin("GridHelper", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_GRID], cmd);

		static float alpha = 0.75f;
		const float channel_min = 0.2f;
		static uint32_t gridVertexCount = 0;
		static GPUBuffer grid;
		if (!grid.IsValid())
		{
			const float h = 0.01f; // avoid z-fight with zero plane
			const int a = 20;
			XMFLOAT4 verts[((a + 1) * 2 + (a + 1) * 2) * 2];

			int count = 0;
			for (int i = 0; i <= a; ++i)
			{
				verts[count++] = XMFLOAT4(i - a * 0.5f, h, -a * 0.5f, 1);
				verts[count++] = (i == a / 2 ? XMFLOAT4(channel_min, channel_min, 1, alpha) : XMFLOAT4(1, 1, 1, alpha));

				verts[count++] = XMFLOAT4(i - a * 0.5f, h, +a * 0.5f, 1);
				verts[count++] = (i == a / 2 ? XMFLOAT4(channel_min, channel_min, 1, alpha) : XMFLOAT4(1, 1, 1, alpha));
			}
			for (int j = 0; j <= a; ++j)
			{
				verts[count++] = XMFLOAT4(-a * 0.5f, h, j - a * 0.5f, 1);
				verts[count++] = (j == a / 2 ? XMFLOAT4(1, channel_min, channel_min, alpha) : XMFLOAT4(1, 1, 1, alpha));

				verts[count++] = XMFLOAT4(+a * 0.5f, h, j - a * 0.5f, 1);
				verts[count++] = (j == a / 2 ? XMFLOAT4(1, channel_min, channel_min, alpha) : XMFLOAT4(1, 1, 1, alpha));
			}

			gridVertexCount = arraysize(verts) / 2;

			GPUBufferDesc bd;
			bd.size = sizeof(verts);
			bd.bind_flags = BindFlag::VERTEX_BUFFER;
			device->CreateBuffer(&bd, verts, &grid);
		}

		MiscCB sb;
		XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
		sb.g_xColor = float4(1, 1, 1, 1);

		device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

		const GPUBuffer* vbs[] = {
			&grid,
		};
		const uint32_t strides[] = {
			sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
		};
		device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, nullptr, cmd);
		device->Draw(gridVertexCount, 0, cmd);

		device->EventEnd(cmd);
	}

	if (VXGI_DEBUG && scene.vxgi.radiance.IsValid())
	{
		device->EventBegin("Debug Voxels", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_VOXEL], cmd);

		MiscCB sb;
		XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
		sb.g_xColor = float4((float)VXGI_DEBUG_CLIPMAP, 1, 1, 1);

		device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

		uint32_t vertexCount = scene.vxgi.res * scene.vxgi.res * scene.vxgi.res;
		if (VXGI_DEBUG_CLIPMAP == VXGI_CLIPMAP_COUNT)
		{
			vertexCount *= VXGI_CLIPMAP_COUNT;
		}
		device->Draw(vertexCount, 0, cmd);

		device->EventEnd(cmd);
	}

	if (debugEmitters)
	{
		device->EventBegin("DebugEmitters", cmd);

		MiscCB sb;
		for (size_t i = 0; i < scene.emitters.GetCount(); ++i)
		{
			const wi::EmittedParticleSystem& emitter = scene.emitters[i];
			Entity entity = scene.emitters.GetEntity(i);
			const MeshComponent* mesh = scene.meshes.GetComponent(emitter.meshID);

			XMMATRIX W = XMLoadFloat4x4(&emitter.worldMatrix) * camera.GetViewProjection();
			if (mesh != nullptr && IsFormatUnorm(mesh->position_format) && !mesh->so_pos.IsValid())
			{
				XMMATRIX R = mesh->aabb.getUnormRemapMatrix();
				W = R * W;
			}

			XMStoreFloat4x4(&sb.g_xTransform, W);
			sb.g_xColor = float4(0, 1, 0, 1);

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			if (mesh == nullptr)
			{
				// No mesh, just draw a box:
				device->BindPipelineState(&PSO_debug[DEBUGRENDERING_CUBE_DEPTH], cmd);
				const GPUBuffer* vbs[] = {
					&wirecubeVB,
				};
				const uint32_t strides[] = {
					sizeof(XMFLOAT4) + sizeof(XMFLOAT4),
				};
				device->BindVertexBuffers(vbs, 0, arraysize(vbs), strides, nullptr, cmd);
				device->BindIndexBuffer(&wirecubeIB, IndexBufferFormat::UINT16, 0, cmd);
				device->DrawIndexed(24, 0, 0, cmd);
			}
			else
			{
				// Draw mesh wireframe:
				device->BindPipelineState(&PSO_debug[DEBUGRENDERING_EMITTER], cmd);
				DebugObjectPushConstants push;
				push.vb_pos_wind = mesh->so_pos.IsValid() ? mesh->so_pos.descriptor_srv : mesh->vb_pos_wind.descriptor_srv;
				device->PushConstants(&push, sizeof(push), cmd);
				device->BindIndexBuffer(&mesh->GetTopologyBuffer(), mesh->GetIndexFormat(), mesh->ib.offset, cmd); // GGMAX 3.159 (BR-0009 m1)

				device->DrawIndexed((uint32_t)mesh->indices.size(), 0, 0, cmd);
			}
		}

		device->EventEnd(cmd);
	}

	if (!paintrads.empty())
	{
		device->EventBegin("Paint Radiuses", cmd);

		device->BindPipelineState(&PSO_debug[DEBUGRENDERING_PAINTRADIUS], cmd);

		for (auto& x : paintrads)
		{
			if (!scene.transforms.Contains(x.objectEntity) ||
				!scene.objects.Contains(x.objectEntity)
				)
			{
				continue;
			}
			const ObjectComponent& object = *scene.objects.GetComponent(x.objectEntity);
			if (scene.meshes.GetCount() < object.mesh_index)
			{
				continue;
			}
			const MeshComponent& mesh = scene.meshes[object.mesh_index];
			const MeshComponent::MeshSubset& subset = mesh.subsets[x.subset];
			if (!scene.materials.Contains(subset.materialID))
			{
				continue;
			}

			GraphicsDevice::GPUAllocation mem = device->AllocateGPU(sizeof(ShaderMeshInstancePointer), cmd);
			ShaderMeshInstancePointer poi;
			poi.Create((uint)scene.objects.GetIndex(x.objectEntity));
			std::memcpy(mem.data, &poi, sizeof(poi));

			device->BindIndexBuffer(&mesh.GetTopologyBuffer(), mesh.GetIndexFormat(), mesh.ib.offset, cmd); // GGMAX 3.159 (BR-0009 m1)

			PaintRadiusCB cb;
			cb.xPaintRadResolution = x.dimensions;
			cb.xPaintRadCenter = x.center;
			cb.xPaintRadRadius = x.radius;
			cb.xPaintRadUVSET = x.uvset;
			cb.xPaintRadBrushRotation = x.rotation;
			cb.xPaintRadBrushShape = x.shape;
			device->BindDynamicConstantBuffer(cb, CB_GETBINDSLOT(PaintRadiusCB), cmd);

			ObjectPushConstants push;
			push.geometryIndex = mesh.geometryOffset + x.subset;
			push.materialIndex = subset.materialIndex;
			push.instances = device->GetDescriptorIndex(&mem.buffer, SubresourceType::SRV);
			push.instance_offset = (uint)mem.offset;
			push.wrapSamplerIndex = device->GetDescriptorIndex(wi::renderer::GetSampler(wi::enums::SAMPLER_OBJECTSHADER));
			push.clampSamplerIndex = device->GetDescriptorIndex(wi::renderer::GetSampler(wi::enums::SAMPLER_OBJECTSHADER_CLAMP));
			device->PushConstants(&push, sizeof(push), cmd);

			device->DrawIndexedInstanced(subset.indexCount, 1, subset.indexOffset, 0, 0, cmd);
		}

		paintrads.clear();

		device->EventEnd(cmd);
	}


	if (debugForceFields)
	{
		device->EventBegin("DebugForceFields", cmd);

		MiscCB sb;
		for (size_t i = 0; i < scene.forces.GetCount(); ++i)
		{
			const ForceFieldComponent& force = scene.forces[i];

			XMStoreFloat4x4(&sb.g_xTransform, camera.GetViewProjection());
			sb.g_xColor = XMFLOAT4(camera.Eye.x, camera.Eye.y, camera.Eye.z, (float)i);

			device->BindDynamicConstantBuffer(sb, CB_GETBINDSLOT(MiscCB), cmd);

			switch (force.type)
			{
			case ForceFieldComponent::Type::Point:
				device->BindPipelineState(&PSO_debug[DEBUGRENDERING_FORCEFIELD_POINT], cmd);
				device->Draw(2880, 0, cmd); // uv-sphere
				break;
			case ForceFieldComponent::Type::Plane:
				device->BindPipelineState(&PSO_debug[DEBUGRENDERING_FORCEFIELD_PLANE], cmd);
				device->Draw(14, 0, cmd); // box
				break;
			}
		}

		device->EventEnd(cmd);
	}

	if (GetRaytraceDebugBVHVisualizerEnabled())
	{
		RayTraceSceneBVH(scene, cmd);
	}

	if (!debugTextStorage.empty())
	{
		device->EventBegin("DebugTexts", cmd);
		const XMMATRIX VP = camera.GetViewProjection();
		const XMMATRIX R = XMLoadFloat3x3(&camera.rotationMatrix);
		struct DebugTextSorter
		{
			const char* text;
			size_t text_len;
			DebugTextParams params;
			float distance;
		};
		static thread_local wi::vector<DebugTextSorter> sorted_texts;
		sorted_texts.clear();
		size_t offset = 0;
		while(offset < debugTextStorage.size())
		{
			auto& x = sorted_texts.emplace_back();
			x.params = *(const DebugTextParams*)(debugTextStorage.data() + offset);
			offset += sizeof(DebugTextParams);
			x.text = (const char*)(debugTextStorage.data() + offset);
			x.text_len = strlen(x.text);
			offset += x.text_len + 1;
			x.distance = wi::math::Distance(x.params.position, camera.Eye);

		}
		std::sort(sorted_texts.begin(), sorted_texts.end(), [](const DebugTextSorter& a, const DebugTextSorter& b) {
			return a.distance > b.distance;
			});
		for (auto& x : sorted_texts)
		{
			wi::font::Params params;
			params.position = x.params.position;
			params.size = x.params.pixel_height;
			params.scaling = 1.0f / params.size * x.params.scaling;
			params.color = wi::Color::fromFloat4(x.params.color);
			params.intensity = x.params.color.w > 1 ? x.params.color.w : 1;
			params.h_align = wi::font::WIFALIGN_CENTER;
			params.v_align = wi::font::WIFALIGN_CENTER;
			params.softness = 0.0f;
			params.shadowColor = wi::Color::Black();
			params.shadow_softness = 0.8f;
			params.customProjection = &VP;
			if (x.params.flags & DebugTextParams::DEPTH_TEST)
			{
				params.enableDepthTest();
			}
			if (x.params.flags & DebugTextParams::CAMERA_FACING)
			{
				params.customRotation = &R;
			}
			if (x.params.flags & DebugTextParams::CAMERA_SCALING)
			{
				params.scaling *= x.distance * 0.05f;
			}
			wi::font::Draw(x.text, x.text_len, params, cmd);
		}
		debugTextStorage.clear();
		device->EventEnd(cmd);
	}

	device->EventEnd(cmd);
}


void DrawWireframeOverlay(
	const Visibility& vis,
	RENDERPASS renderPass,
	CommandList cmd
)
{
	if (GetWireframeMode() != WIREFRAME_OVERLAY || renderPass == RENDERPASS_ENVMAPCAPTURE)
		return;

	if (renderPass != RENDERPASS_MAIN)
		return; // Only render wireframe overlay for main pass

	if (vis.visibleObjects.empty())
		return;

	// Draw the scene again with wireframe PSOs to create an overlay effect
	DrawScene(
		vis,
		renderPass,
		cmd,
		DRAWSCENE_OPAQUE |
		DRAWSCENE_WIREFRAME_OVERLAY |
		DRAWSCENE_TESSELLATION
	);
}


void ComputeVolumetricCloudShadows(
	CommandList cmd,
	const Texture* weatherMapFirst,
	const Texture* weatherMapSecond)
{
	device->EventBegin("RenderVolumetricCloudShadows", cmd);
	auto range = wi::profiler::BeginRangeGPU("Volumetric Clouds Shadow", cmd);

	BindCommonResources(cmd);

	const TextureDesc& desc = textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW].GetDesc();
	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Cloud shadow render pass:
	{
		device->EventBegin("Volumetric Cloud Rendering Shadow", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_SHADOW_RENDER], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&texture_shapeNoise, 0, cmd);
		device->BindResource(&texture_detailNoise, 1, cmd);
		device->BindResource(&texture_curlNoise, 2, cmd);

		if (weatherMapFirst != nullptr)
		{
			device->BindResource(weatherMapFirst, 3, cmd);
		}
		else
		{
			device->BindResource(&texture_weatherMap, 3, cmd);
		}

		if (weatherMapSecond != nullptr)
		{
			device->BindResource(weatherMapSecond, 4, cmd);
		}
		else
		{
			device->BindResource(&texture_weatherMap, 4, cmd);
		}

		const GPUResource* uavs[] = {
			&textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW], textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW].desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW].GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW].GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW].desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	Postprocess_Blur_Gaussian(
		textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW],
		textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW_GAUSSIAN_TEMP],
		textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW],
		cmd,
		-1, -1,
		false // wide
	);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

void ComputeSkyAtmosphereTextures(CommandList cmd)
{
	device->EventBegin("ComputeSkyAtmosphereTextures", cmd);
	auto range = wi::profiler::BeginRangeGPU("SkyAtmosphere Textures", cmd);

	BindCommonResources(cmd);

	// Transmittance Lut pass:
	{
		device->EventBegin("TransmittanceLut", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SKYATMOSPHERE_TRANSMITTANCELUT], cmd);

		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], 0, cmd); // empty
		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], 1, cmd); // empty
		device->BindResource(&textures[TEXTYPE_2D_VOLUMETRICCLOUDS_SHADOW], 2, cmd);

		const GPUResource* uavs[] = {
			&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT].desc.layout, ResourceState::UNORDERED_ACCESS)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		const int threadSize = 8;
		const int transmittanceLutWidth = textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT].GetDesc().width;
		const int transmittanceLutHeight = textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT].GetDesc().height;
		const int transmittanceLutThreadX = static_cast<uint32_t>(std::ceil(transmittanceLutWidth / threadSize));
		const int transmittanceLutThreadY = static_cast<uint32_t>(std::ceil(transmittanceLutHeight / threadSize));

		device->Dispatch(transmittanceLutThreadX, transmittanceLutThreadY, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT].desc.layout)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// MultiScattered Luminance Lut pass:
	{
		device->EventBegin("MultiScatteredLuminanceLut", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], cmd);

		// Use transmittance from previous pass
		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], 0, cmd);
		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], 1, cmd); // empty

		const GPUResource* uavs[] = {
			&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT].desc.layout, ResourceState::UNORDERED_ACCESS)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		const int multiScatteredLutWidth = textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT].GetDesc().width;
		const int multiScatteredLutHeight = textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT].GetDesc().height;

		device->Dispatch(multiScatteredLutWidth, multiScatteredLutHeight, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT].desc.layout)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Environment Luminance Lut pass:
	{
		device->EventBegin("EnvironmentLuminanceLut", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SKYATMOSPHERE_SKYLUMINANCELUT], cmd);

		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], 0, cmd);
		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], 1, cmd);

		const GPUResource* uavs[] = {
			&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT], textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT].desc.layout, ResourceState::UNORDERED_ACCESS)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		const int environmentLutWidth = textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT].GetDesc().width;
		const int environmentLutHeight = textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT].GetDesc().height;

		device->Dispatch(environmentLutWidth, environmentLutHeight, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_2D_SKYATMOSPHERE_SKYLUMINANCELUT].desc.layout)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	device->EventEnd(cmd);

	wi::profiler::EndRange(range);
}
void ComputeSkyAtmosphereSkyViewLut(CommandList cmd)
{
	const int threadSize = 8;
	const int skyViewLutWidth = textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT].GetDesc().width;
	const int skyViewLutHeight = textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT].GetDesc().height;
	const int skyViewLutThreadX = static_cast<uint32_t>(std::ceil(skyViewLutWidth / threadSize));
	const int skyViewLutThreadY = static_cast<uint32_t>(std::ceil(skyViewLutHeight / threadSize));
	if (skyViewLutThreadX * skyViewLutThreadY < 1)
		return;

	device->EventBegin("ComputeSkyAtmosphereSkyViewLut", cmd);

	BindCommonResources(cmd);

	// Sky View Lut pass:
	{
		device->EventBegin("SkyViewLut", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SKYATMOSPHERE_SKYVIEWLUT], cmd);

		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], 0, cmd);
		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], 1, cmd);

		const GPUResource* uavs[] = {
			&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT], textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT].desc.layout, ResourceState::UNORDERED_ACCESS)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(skyViewLutThreadX, skyViewLutThreadY, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_2D_SKYATMOSPHERE_SKYVIEWLUT].desc.layout)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	device->EventEnd(cmd);
}
void ComputeSkyAtmosphereCameraVolumeLut(CommandList cmd)
{
	device->EventBegin("ComputeSkyAtmosphereCameraVolumeLut", cmd);

	BindCommonResources(cmd);

	// Camera Volume Lut pass:
	{
		device->EventBegin("CameraVolumeLut", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SKYATMOSPHERE_CAMERAVOLUMELUT], cmd);

		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_TRANSMITTANCELUT], 0, cmd);
		device->BindResource(&textures[TEXTYPE_2D_SKYATMOSPHERE_MULTISCATTEREDLUMINANCELUT], 1, cmd);

		const GPUResource* uavs[] = {
			&textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT], textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT].desc.layout, ResourceState::UNORDERED_ACCESS)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		const int threadSize = 8;
		const int cameraVolumeLutWidth = textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT].GetDesc().width;
		const int cameraVolumeLutHeight = textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT].GetDesc().height;
		const int cameraVolumeLutDepth = textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT].GetDesc().depth;
		const int cameraVolumeLutThreadX = static_cast<uint32_t>(std::ceil(cameraVolumeLutWidth / threadSize));
		const int cameraVolumeLutThreadY = static_cast<uint32_t>(std::ceil(cameraVolumeLutHeight / threadSize));
		const int cameraVolumeLutThreadZ = static_cast<uint32_t>(std::ceil(cameraVolumeLutDepth / threadSize));

		device->Dispatch(cameraVolumeLutThreadX, cameraVolumeLutThreadY, cameraVolumeLutThreadZ, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT], ResourceState::UNORDERED_ACCESS, textures[TEXTYPE_3D_SKYATMOSPHERE_CAMERAVOLUMELUT].desc.layout)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	device->EventEnd(cmd);
}

void DrawSky(const Scene& scene, CommandList cmd)
{
	device->EventBegin("DrawSky", cmd);

	if (scene.weather.skyMap.IsValid())
	{
		device->BindPipelineState(&PSO_sky[SKYRENDERING_STATIC], cmd);
	}
	else
	{
		device->BindPipelineState(&PSO_sky[SKYRENDERING_DYNAMIC], cmd);
	}

	BindCommonResources(cmd);

	device->Draw(3, 0, cmd);

	device->EventEnd(cmd);
}
void DrawSun(CommandList cmd)
{
	device->EventBegin("DrawSun", cmd);

	device->BindPipelineState(&PSO_sky[SKYRENDERING_SUN], cmd);

	BindCommonResources(cmd);

	device->Draw(3, 0, cmd);

	device->EventEnd(cmd);
}


void RefreshEnvProbes(const Visibility& vis, CommandList cmd)
{
	device->EventBegin("EnvironmentProbe Refresh", cmd);
	auto range = wi::profiler::BeginRangeGPU("Environment Probe Refresh", cmd);

	BindCommonResources(cmd);

	const float zNearP = vis.camera->zNearP;
	const float zFarP = vis.camera->zFarP;
	const float zNearPRcp = 1.0f / zNearP;
	const float zFarPRcp = 1.0f / zFarP;

	auto render_probe = [&](const EnvironmentProbeComponent& probe, const AABB& probe_aabb) {

		Viewport vp;
		vp.height = vp.width = (float)probe.texture.desc.width;
		device->BindViewports(1, &vp, cmd);

		SHCAM cameras[6];
		CreateCubemapCameras(probe.position, zNearP, zFarP, cameras, arraysize(cameras));

		CameraCB cb;
		cb.init();
		for (uint32_t i = 0; i < arraysize(cameras); ++i)
		{
			XMStoreFloat4x4(&cb.cameras[i].view_projection, cameras[i].view_projection);
			XMMATRIX invVP = XMMatrixInverse(nullptr, cameras[i].view_projection);
			XMStoreFloat4x4(&cb.cameras[i].inverse_view_projection, invVP);
			cb.cameras[i].position = probe.position;
			cb.cameras[i].output_index = i;
			cb.cameras[i].z_near = zNearP;
			cb.cameras[i].z_near_rcp = zNearPRcp;
			cb.cameras[i].z_far = zFarP;
			cb.cameras[i].z_far_rcp = zFarPRcp;
			cb.cameras[i].z_range = abs(zFarP - zNearP);
			cb.cameras[i].z_range_rcp = 1.0f / std::max(0.0001f, cb.cameras[i].z_range);
			cb.cameras[i].internal_resolution = uint2(probe.texture.desc.width, probe.texture.desc.height);
			cb.cameras[i].internal_resolution_rcp.x = 1.0f / cb.cameras[i].internal_resolution.x;
			cb.cameras[i].internal_resolution_rcp.y = 1.0f / cb.cameras[i].internal_resolution.y;
			cb.cameras[i].sample_count = probe.GetSampleCount();

			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersNEAR[0], XMVector3TransformCoord(XMVectorSet(-1, 1, 1, 1), invVP));
			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersNEAR[1], XMVector3TransformCoord(XMVectorSet(1, 1, 1, 1), invVP));
			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersNEAR[2], XMVector3TransformCoord(XMVectorSet(-1, -1, 1, 1), invVP));
			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersNEAR[3], XMVector3TransformCoord(XMVectorSet(1, -1, 1, 1), invVP));
			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersFAR[0], XMVector3TransformCoord(XMVectorSet(-1, 1, 0, 1), invVP));
			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersFAR[1], XMVector3TransformCoord(XMVectorSet(1, 1, 0, 1), invVP));
			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersFAR[2], XMVector3TransformCoord(XMVectorSet(-1, -1, 0, 1), invVP));
			XMStoreFloat4(&cb.cameras[i].frustum_corners.cornersFAR[3], XMVector3TransformCoord(XMVectorSet(1, -1, 0, 1), invVP));

		}
		device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);

		if (vis.scene->weather.IsRealisticSky())
		{
			// Update skyatmosphere textures, since each probe has different positions
			ComputeSkyAtmosphereSkyViewLut(cmd);
		}

		Texture envrenderingDepthBuffer;
		Texture envrenderingColorBuffer_MSAA;
		Texture envrenderingColorBuffer;
		Texture envrenderingColorBuffer_Filtered;

		// Find temporary render textures to fit request, or create new ones if they don't exist:
		union RenderTextureID
		{
			struct
			{
				uint32_t width : 16;
				uint32_t sample_count : 3;
				uint32_t is_depth : 1;
				uint32_t is_filtered : 1;
			} bits;
			uint32_t raw;
		};
		static wi::unordered_map<uint32_t, Texture> render_textures;
		// GGMAX (Lee 2026-12-04): one DSV per cube face of each capture depth buffer, so the six faces are cleared
		// one slice at a time. The DX11 build found recent NVIDIA drivers leave stale depth in some slices when ONE
		// ClearDepthStencilView covers a six-slice TEXTURE2DARRAY view (its point-light cube shadows); this capture
		// buffer is the only six-slice depth view the DX12 build clears. -1 = not made (the old whole clear is used).
		struct GGEnvDepthSlices { int dsv[6] = { -1, -1, -1, -1, -1, -1 }; };
		static wi::unordered_map<uint32_t, GGEnvDepthSlices> gg_env_depth_slices;
		GGEnvDepthSlices ggEnvDepthSlices;
		static std::mutex locker;
		{
			const uint32_t required_sample_count = probe.GetSampleCount();

			std::scoped_lock lck(locker);
			RenderTextureID id_depth = {};
			id_depth.bits.width = probe.resolution;
			id_depth.bits.sample_count = required_sample_count;
			id_depth.bits.is_depth = 1;
			id_depth.bits.is_filtered = 0;
			envrenderingDepthBuffer = render_textures[id_depth.raw];

			RenderTextureID id_color = {};
			id_color.bits.width = probe.resolution;
			id_color.bits.sample_count = 1;
			id_color.bits.is_depth = 0;
			id_color.bits.is_filtered = 0;
			envrenderingColorBuffer = render_textures[id_color.raw];

			RenderTextureID id_color_filtered = {};
			id_color_filtered.bits.width = probe.resolution;
			id_color_filtered.bits.sample_count = 1;
			id_color_filtered.bits.is_depth = 0;
			id_color_filtered.bits.is_filtered = 1;
			envrenderingColorBuffer_Filtered = render_textures[id_color_filtered.raw];

			TextureDesc desc;
			desc.array_size = 6;
			desc.height = probe.resolution;
			desc.width = probe.resolution;
			desc.usage = Usage::DEFAULT;

			if (!envrenderingDepthBuffer.IsValid())
			{
				desc.mip_levels = 1;
				desc.bind_flags = BindFlag::DEPTH_STENCIL | BindFlag::SHADER_RESOURCE;
				desc.format = format_depthbuffer_envprobe;
				desc.layout = ResourceState::SHADER_RESOURCE;
				desc.sample_count = required_sample_count;
				if (required_sample_count == 1)
				{
					desc.misc_flags = ResourceMiscFlag::TEXTURECUBE;
				}
				device->CreateTexture(&desc, nullptr, &envrenderingDepthBuffer);
				device->SetName(&envrenderingDepthBuffer, "envrenderingDepthBuffer");
				render_textures[id_depth.raw] = envrenderingDepthBuffer;
				GGEnvDepthSlices slices;
				for (uint32_t face = 0; face < 6 && face < desc.array_size; ++face)
					slices.dsv[face] = device->CreateSubresource(&envrenderingDepthBuffer, SubresourceType::DSV, face, 1, 0, 1);
				gg_env_depth_slices[id_depth.raw] = slices;

				std::string info;
				info += "Created envprobe depth buffer for request";
				info += "\n\tResolution = " + std::to_string(desc.width) + " * " + std::to_string(desc.height) + " * 6";
				info += "\n\tSample Count = " + std::to_string(desc.sample_count);
				info += "\n\tMip Levels = " + std::to_string(desc.mip_levels);
				info += "\n\tFormat = ";
				info += GetFormatString(desc.format);
				info += "\n\tMemory = " + wi::helper::GetMemorySizeText(ComputeTextureMemorySizeInBytes(desc)) + "\n";
				wi::backlog::post(info);
			}

			ggEnvDepthSlices = gg_env_depth_slices[id_depth.raw]; // copied under the lock

			if (!envrenderingColorBuffer.IsValid())
			{
				desc.mip_levels = probe.texture.desc.mip_levels;
				desc.bind_flags = BindFlag::RENDER_TARGET | BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
				desc.format = format_rendertarget_envprobe;
				desc.layout = ResourceState::SHADER_RESOURCE;
				desc.misc_flags = ResourceMiscFlag::TEXTURECUBE;
				desc.sample_count = 1;
				device->CreateTexture(&desc, nullptr, &envrenderingColorBuffer);
				device->SetName(&envrenderingColorBuffer, "envrenderingColorBuffer");
				render_textures[id_color.raw] = envrenderingColorBuffer;

				// Cubes per mip level:
				for (uint32_t i = 0; i < envrenderingColorBuffer.desc.mip_levels; ++i)
				{
					int subresource_index;
					subresource_index = device->CreateSubresource(&envrenderingColorBuffer, SubresourceType::SRV, 0, envrenderingColorBuffer.desc.array_size, i, 1);
					assert(subresource_index == i);
					subresource_index = device->CreateSubresource(&envrenderingColorBuffer, SubresourceType::UAV, 0, envrenderingColorBuffer.desc.array_size, i, 1);
					assert(subresource_index == i);
				}

				std::string info;
				info += "Created envprobe render target for request";
				info += "\n\tResolution = " + std::to_string(desc.width) + " * " + std::to_string(desc.height) + " * 6";
				info += "\n\tSample Count = " + std::to_string(desc.sample_count);
				info += "\n\tMip Levels = " + std::to_string(desc.mip_levels);
				info += "\n\tFormat = ";
				info += GetFormatString(desc.format);
				info += "\n\tMemory = " + wi::helper::GetMemorySizeText(ComputeTextureMemorySizeInBytes(desc)) + "\n";
				wi::backlog::post(info);
			}

			if (!envrenderingColorBuffer_Filtered.IsValid())
			{
				desc.mip_levels = probe.texture.desc.mip_levels;
				desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
				desc.format = format_rendertarget_envprobe;
				desc.layout = ResourceState::SHADER_RESOURCE;
				desc.misc_flags = ResourceMiscFlag::TEXTURECUBE;
				desc.sample_count = 1;
				device->CreateTexture(&desc, nullptr, &envrenderingColorBuffer_Filtered);
				device->SetName(&envrenderingColorBuffer_Filtered, "envrenderingColorBuffer_Filtered");
				render_textures[id_color_filtered.raw] = envrenderingColorBuffer_Filtered;

				// Cubes per mip level:
				for (uint32_t i = 0; i < envrenderingColorBuffer_Filtered.desc.mip_levels; ++i)
				{
					int subresource_index;
					subresource_index = device->CreateSubresource(&envrenderingColorBuffer_Filtered, SubresourceType::SRV, 0, envrenderingColorBuffer_Filtered.desc.array_size, i, 1);
					assert(subresource_index == i);
					subresource_index = device->CreateSubresource(&envrenderingColorBuffer_Filtered, SubresourceType::UAV, 0, envrenderingColorBuffer_Filtered.desc.array_size, i, 1);
					assert(subresource_index == i);
				}

				std::string info;
				info += "Created envprobe filtering target for request";
				info += "\n\tResolution = " + std::to_string(desc.width) + " * " + std::to_string(desc.height) + " * 6";
				info += "\n\tSample Count = " + std::to_string(desc.sample_count);
				info += "\n\tMip Levels = " + std::to_string(desc.mip_levels);
				info += "\n\tFormat = ";
				info += GetFormatString(desc.format);
				info += "\n\tMemory = " + wi::helper::GetMemorySizeText(ComputeTextureMemorySizeInBytes(desc)) + "\n";
				wi::backlog::post(info);
			}

			if (required_sample_count > 1)
			{
				RenderTextureID id_color_msaa = {};
				id_color_msaa.bits.width = probe.resolution;
				id_color_msaa.bits.sample_count = required_sample_count;
				id_color_msaa.bits.is_depth = 0;
				id_color_msaa.bits.is_filtered = 0;
				envrenderingColorBuffer_MSAA = render_textures[id_color_msaa.raw];

				if (!envrenderingColorBuffer_MSAA.IsValid())
				{
					desc.sample_count = required_sample_count;
					desc.mip_levels = 1;
					desc.bind_flags = BindFlag::RENDER_TARGET;
					desc.misc_flags = ResourceMiscFlag::TRANSIENT_ATTACHMENT;
					desc.layout = ResourceState::RENDERTARGET;
					desc.format = format_rendertarget_envprobe;
					device->CreateTexture(&desc, nullptr, &envrenderingColorBuffer_MSAA);
					device->SetName(&envrenderingColorBuffer_MSAA, "envrenderingColorBuffer_MSAA");
					render_textures[id_color_msaa.raw] = envrenderingColorBuffer_MSAA;

					std::string info;
					info += "Created envprobe render target for request";
					info += "\n\tResolution = " + std::to_string(desc.width) + " * " + std::to_string(desc.height) + " * 6";
					info += "\n\tSample Count = " + std::to_string(desc.sample_count);
					info += "\n\tMip Levels = " + std::to_string(desc.mip_levels);
					info += "\n\tFormat = ";
					info += GetFormatString(desc.format);
					info += "\n\tMemory = " + wi::helper::GetMemorySizeText(ComputeTextureMemorySizeInBytes(desc)) + "\n";
					wi::backlog::post(info);
				}
			}
		}

		// GGMAX (Lee 2026-12-04): clear the capture depth one cube face at a time (see gg_env_depth_slices), then
		// LOAD it in the capture pass. Each pass's barriers cover only its own slice (subresource), so every slice
		// ends in DEPTHSTENCIL and the capture pass starts from there. Any slice view missing: the old single clear.
		bool ggSliceCleared = envrenderingDepthBuffer.desc.array_size == 6;
		for (int face = 0; face < 6 && ggSliceCleared; ++face)
			ggSliceCleared = ggEnvDepthSlices.dsv[face] >= 0;
		if (ggSliceCleared)
		{
			device->EventBegin("EnvProbe depth per-face clear", cmd);
			for (int face = 0; face < 6; ++face)
			{
				const RenderPassImage rp_clear[] = {
					RenderPassImage::DepthStencil(
						&envrenderingDepthBuffer,
						RenderPassImage::LoadOp::CLEAR,
						RenderPassImage::StoreOp::STORE,
						ResourceState::SHADER_RESOURCE,
						ResourceState::DEPTHSTENCIL,
						ResourceState::DEPTHSTENCIL,
						ggEnvDepthSlices.dsv[face]
					),
				};
				device->RenderPassBegin(rp_clear, arraysize(rp_clear), cmd);
				device->RenderPassEnd(cmd);
			}
			device->EventEnd(cmd);
		}
		const RenderPassImage::LoadOp ggDepthLoad = ggSliceCleared ? RenderPassImage::LoadOp::LOAD : RenderPassImage::LoadOp::CLEAR;
		const ResourceState ggDepthBefore = ggSliceCleared ? ResourceState::DEPTHSTENCIL : ResourceState::SHADER_RESOURCE;

		if (probe.IsMSAA())
		{
			const RenderPassImage rp[] = {
				RenderPassImage::RenderTarget(
					&envrenderingColorBuffer_MSAA,
					RenderPassImage::LoadOp::CLEAR,
					RenderPassImage::StoreOp::DONTCARE,
					ResourceState::RENDERTARGET,
					ResourceState::RENDERTARGET
				),
				RenderPassImage::Resolve(
					&envrenderingColorBuffer,
					ResourceState::SHADER_RESOURCE,
					ResourceState::SHADER_RESOURCE,
					0
				),
				RenderPassImage::DepthStencil(
					&envrenderingDepthBuffer,
					ggDepthLoad,
					RenderPassImage::StoreOp::STORE,
					ggDepthBefore,
					ResourceState::DEPTHSTENCIL,
					ResourceState::SHADER_RESOURCE
				),
			};
			device->RenderPassBegin(rp, arraysize(rp), cmd);
		}
		else
		{
			const RenderPassImage rp[] = {
				RenderPassImage::DepthStencil(
					&envrenderingDepthBuffer,
					ggDepthLoad,
					RenderPassImage::StoreOp::STORE,
					ggDepthBefore,
					ResourceState::DEPTHSTENCIL,
					ResourceState::SHADER_RESOURCE
				),
				RenderPassImage::RenderTarget(
					&envrenderingColorBuffer,
					RenderPassImage::LoadOp::CLEAR,
					RenderPassImage::StoreOp::STORE,
					ResourceState::SHADER_RESOURCE,
					ResourceState::SHADER_RESOURCE
				)
			};
			device->RenderPassBegin(rp, arraysize(rp), cmd);
		}

		// Scene will only be rendered if this is a real probe entity:
		if (probe_aabb.layerMask & vis.layerMask)
		{
			Sphere culler(probe.position, zFarP);

			renderQueue.init();
			for (size_t i = 0; i < vis.scene->aabb_objects.size(); ++i)
			{
				const AABB& aabb = vis.scene->aabb_objects[i];
				if ((aabb.layerMask & vis.layerMask) && (aabb.layerMask & probe_aabb.layerMask) && culler.intersects(aabb))
				{
					const ObjectComponent& object = vis.scene->objects[i];
					if (object.IsRenderable() && !object.IsNotVisibleInReflections())
					{
						uint8_t camera_mask = 0;
						for (uint32_t camera_index = 0; camera_index < arraysize(cameras); ++camera_index)
						{
							if (cameras[camera_index].frustum.CheckBoxFast(aabb))
							{
								camera_mask |= 1 << camera_index;
							}
						}
						if (camera_mask == 0)
							continue;

						renderQueue.add(object.mesh_index, uint32_t(i), 0, object.sort_bits, camera_mask);
					}
				}
			}

			if (!renderQueue.empty())
			{
				RenderMeshes(vis, renderQueue, RENDERPASS_ENVMAPCAPTURE, FILTER_ALL, cmd, 0, arraysize(cameras));
			}
		}

		// sky
		{
			if (vis.scene->weather.skyMap.IsValid())
			{
				device->BindPipelineState(&PSO_sky[SKYRENDERING_ENVMAPCAPTURE_STATIC], cmd);
			}
			else
			{
				device->BindPipelineState(&PSO_sky[SKYRENDERING_ENVMAPCAPTURE_DYNAMIC], cmd);
			}

			device->DrawInstanced(240, 6, 0, 0, cmd); // 6 instances so it will be replicated for every cubemap face
		}

		if (probe_aabb.layerMask & vis.layerMask) // only draw light visualizers if this is a hand placed probe
		{
			DrawLightVisualizers(vis, cmd, 6); // 6 instances so it will be replicated for every cubemap face
		}

		// Custom scene draw (terrain/trees in env probes):
		if (customDraw_EnvProbe)
		{
			Sphere culler_sphere(probe.position, zFarP);
			Frustum frusta[6];
			for (int i = 0; i < 6; i++) frusta[i] = cameras[i].frustum;
			customDraw_EnvProbe(&culler_sphere, frusta, 6, cmd);
		}

		device->RenderPassEnd(cmd);

		// Compute Aerial Perspective for environment map
		if (vis.scene->weather.IsRealisticSky() && vis.scene->weather.IsRealisticSkyAerialPerspective() && (probe_aabb.layerMask & vis.layerMask))
		{
			if (probe.IsMSAA())
			{
				device->EventBegin("Aerial Perspective Capture [MSAA]", cmd);
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_AERIALPERSPECTIVE_CAPTURE_MSAA], cmd);
			}
			else
			{
				device->EventBegin("Aerial Perspective Capture", cmd);
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_AERIALPERSPECTIVE_CAPTURE], cmd);
			}

			device->BindResource(&envrenderingDepthBuffer, 0, cmd);

			TextureDesc desc = envrenderingColorBuffer.GetDesc();

			AerialPerspectiveCapturePushConstants push;
			push.resolution.x = desc.width;
			push.resolution.y = desc.height;
			push.resolution_rcp.x = 1.0f / push.resolution.x;
			push.resolution_rcp.y = 1.0f / push.resolution.y;
			push.texture_input = device->GetDescriptorIndex(&envrenderingColorBuffer, SubresourceType::SRV);
			push.texture_output = device->GetDescriptorIndex(&envrenderingColorBuffer, SubresourceType::UAV);

			device->PushConstants(&push, sizeof(push), cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&envrenderingColorBuffer, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->Dispatch(
				(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				6,
				cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&envrenderingColorBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
		}

		// Compute Volumetric Clouds for environment map
		if (vis.scene->weather.IsVolumetricClouds() && (probe_aabb.layerMask & vis.layerMask))
		{
			if (probe.IsMSAA())
			{
				device->EventBegin("Volumetric Cloud Rendering Capture [MSAA]", cmd);
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_RENDER_CAPTURE_MSAA], cmd);
			}
			else
			{
				device->EventBegin("Volumetric Cloud Rendering Capture", cmd);
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_RENDER_CAPTURE], cmd);
			}

			device->BindResource(&envrenderingDepthBuffer, 5, cmd);

			device->BindResource(&texture_shapeNoise, 0, cmd);
			device->BindResource(&texture_detailNoise, 1, cmd);
			device->BindResource(&texture_curlNoise, 2, cmd);

			if (vis.scene->weather.volumetricCloudsWeatherMapFirst.IsValid())
			{
				device->BindResource(&vis.scene->weather.volumetricCloudsWeatherMapFirst.GetTexture(), 3, cmd);
			}
			else
			{
				device->BindResource(&texture_weatherMap, 3, cmd);
			}

			if (vis.scene->weather.volumetricCloudsWeatherMapSecond.IsValid())
			{
				device->BindResource(&vis.scene->weather.volumetricCloudsWeatherMapSecond.GetTexture(), 4, cmd);
			}
			else
			{
				device->BindResource(&texture_weatherMap, 4, cmd);
			}

			TextureDesc desc = envrenderingColorBuffer.GetDesc();

			VolumetricCloudCapturePushConstants push;
			push.resolution.x = desc.width;
			push.resolution.y = desc.height;
			push.resolution_rcp.x = 1.0f / push.resolution.x;
			push.resolution_rcp.y = 1.0f / push.resolution.y;
			push.texture_input = device->GetDescriptorIndex(&envrenderingColorBuffer, SubresourceType::SRV);
			push.texture_output = device->GetDescriptorIndex(&envrenderingColorBuffer, SubresourceType::UAV);

			if (probe.IsRealTime())
			{
				push.maxStepCount = 32;
				push.LODMin = 3;
				push.shadowSampleCount = 3;
				push.groundContributionSampleCount = 2;
			}
			else
			{
				// Use same parameters as current view
				push.maxStepCount = vis.scene->weather.volumetricCloudParameters.maxStepCount;
				push.LODMin = vis.scene->weather.volumetricCloudParameters.LODMin;
				push.shadowSampleCount = vis.scene->weather.volumetricCloudParameters.shadowSampleCount;
				push.groundContributionSampleCount = vis.scene->weather.volumetricCloudParameters.groundContributionSampleCount;
			}

			device->PushConstants(&push, sizeof(push), cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&envrenderingColorBuffer, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->Dispatch(
				(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				6,
				cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&envrenderingColorBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
		}

		GenerateMipChain(envrenderingColorBuffer, MIPGENFILTER_LINEAR, cmd);

		// Filter the enviroment map mip chain according to BRDF:
		//	A bit similar to MIP chain generation, but its input is the MIP-mapped texture,
		//	and we generatethe filtered MIPs from bottom to top.
		device->EventBegin("FilterEnvMap", cmd);
		{
			// Copy over whole:
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&envrenderingColorBuffer, envrenderingColorBuffer.desc.layout, ResourceState::COPY_SRC),
					GPUBarrier::Image(&envrenderingColorBuffer_Filtered, envrenderingColorBuffer_Filtered.desc.layout, ResourceState::COPY_DST),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
			device->CopyResource(&envrenderingColorBuffer_Filtered, &envrenderingColorBuffer, cmd);
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&envrenderingColorBuffer, ResourceState::COPY_SRC, envrenderingColorBuffer.desc.layout),
					GPUBarrier::Image(&envrenderingColorBuffer_Filtered, ResourceState::COPY_DST, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			TextureDesc desc = envrenderingColorBuffer_Filtered.GetDesc();

			device->BindComputeShader(&shaders[CSTYPE_FILTERENVMAP], cmd);

			int mip_start = desc.mip_levels - 1;
			desc.width = std::max(1u, desc.width >> mip_start);
			desc.height = std::max(1u, desc.height >> mip_start);
			for (int i = mip_start; i > 0; --i)
			{
				FilterEnvmapPushConstants push;
				push.filterResolution.x = desc.width;
				push.filterResolution.y = desc.height;
				push.filterResolution_rcp.x = 1.0f / push.filterResolution.x;
				push.filterResolution_rcp.y = 1.0f / push.filterResolution.y;
				push.filterRoughness = (float)i / (float)(desc.mip_levels - 1);
				if (probe_aabb.layerMask & vis.layerMask)
				{
					// real probe:
					if (probe.IsRealTime())
					{
						push.filterRayCount = 1024;
					}
					else
					{
						push.filterRayCount = 8192;
					}
				}
				else
				{
					// dummy probe, reduced ray count:
					push.filterRayCount = 64;
				}
				// GGMAX 2.90: per-probe brightness baked into the filtered mips (DX11 parity)
				push.filterBrightness = probe.filterBrightness;
				push.texture_input = device->GetDescriptorIndex(&envrenderingColorBuffer, SubresourceType::SRV);
				push.texture_output = device->GetDescriptorIndex(&envrenderingColorBuffer_Filtered, SubresourceType::UAV, i);
				device->PushConstants(&push, sizeof(push), cmd);

				device->Dispatch(
					(desc.width + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE,
					(desc.height + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE,
					6,
					cmd
				);

				desc.width *= 2;
				desc.height *= 2;
			}

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&envrenderingColorBuffer_Filtered, ResourceState::UNORDERED_ACCESS, envrenderingColorBuffer_Filtered.desc.layout),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}
		device->EventEnd(cmd);

		// Finally, the complete envmap is block compressed into the probe's texture:
		BlockCompress(envrenderingColorBuffer_Filtered, probe.texture, cmd);
	};

	if (vis.scene->probes.GetCount() == 0)
	{
		// In this case, there are no probes, so the sky will be rendered to first envmap:
		const EnvironmentProbeComponent& probe = vis.scene->global_dynamic_probe;

		AABB probe_aabb;
		probe_aabb.layerMask = 0;
		if (probe.texture.IsValid())
		{
			render_probe(probe, probe_aabb);
		}
	}
	else
	{
		bool rendered_anything = false;
		for (size_t i = 0; i < vis.scene->probes.GetCount(); ++i)
		{
			const EnvironmentProbeComponent& probe = vis.scene->probes[i];
			const AABB& probe_aabb = vis.scene->aabb_probes[i];

			if ((probe_aabb.layerMask & vis.layerMask) && probe.render_dirty && probe.texture.IsValid())
			{
				if (probe.IsRealTime())
				{
					probe.realtime_time_accumulator += vis.scene->dt;
				}

				if (probe.ShouldRenderThisFrame())
				{
					probe.render_dirty = false;
					probe.first_render = false;
					probe.realtime_time_accumulator = 0.0f;
					render_probe(probe, probe_aabb);
					rendered_anything = true;
				}
			}
		}

		// Reset SkyAtmosphere SkyViewLut after usage:
		if (rendered_anything)
		{
			CameraCB cb;
			cb.init();
			cb.cameras[0].position = vis.camera->Eye;
			device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);

			ComputeSkyAtmosphereSkyViewLut(cmd);
		}
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd); // EnvironmentProbe Refresh
}

void RefreshImpostors(const Scene& scene, CommandList cmd)
{
	if (!scene.impostorArray.IsValid())
		return;

	device->EventBegin("Impostor Refresh", cmd);

	Viewport viewport;
	viewport.width = viewport.height = (float)scene.impostorTextureDim;
	device->BindViewports(1, &viewport, cmd);

	BindCommonResources(cmd);

	for (uint32_t impostorIndex = 0; impostorIndex < scene.impostors.GetCount(); ++impostorIndex)
	{
		const ImpostorComponent& impostor = scene.impostors[impostorIndex];
		if (!impostor.render_dirty || impostor.textureIndex < 0)
			continue;
		impostor.render_dirty = false;

		Entity entity = scene.impostors.GetEntity(impostorIndex);
		const MeshComponent& mesh = *scene.meshes.GetComponent(entity);

		// impostor camera will fit around mesh bounding sphere:
		const Sphere boundingsphere = mesh.GetBoundingSphere();

		device->BindIndexBuffer(&mesh.GetTopologyBuffer(), mesh.GetIndexFormat(), mesh.ib.offset, cmd); // GGMAX 3.159 (BR-0009 m1)

		for (size_t i = 0; i < impostorCaptureAngles; ++i)
		{
			CameraComponent impostorcamera;
			impostorcamera.SetCustomProjectionEnabled(true);
			TransformComponent camera_transform;

			camera_transform.ClearTransform();
			camera_transform.Translate(boundingsphere.center);

			XMMATRIX P = XMMatrixOrthographicOffCenterLH(-boundingsphere.radius, boundingsphere.radius, -boundingsphere.radius, boundingsphere.radius, -boundingsphere.radius, boundingsphere.radius);
			XMStoreFloat4x4(&impostorcamera.Projection, P);
			XMVECTOR Q = XMQuaternionNormalize(XMQuaternionRotationAxis(XMVectorSet(0, 1, 0, 0), XM_2PI * (float)i / (float)impostorCaptureAngles));
			XMStoreFloat4(&camera_transform.rotation_local, Q);

			camera_transform.UpdateTransform();
			impostorcamera.TransformCamera(camera_transform);
			impostorcamera.UpdateCamera();

			if (IsFormatUnorm(mesh.position_format))
			{
				XMMATRIX VP = impostorcamera.GetViewProjection();
				VP = mesh.aabb.getUnormRemapMatrix() * VP;
				XMStoreFloat4x4(&impostorcamera.VP, VP);
			}

			BindCameraCB(impostorcamera, impostorcamera, impostorcamera, cmd);

			int slice = int(impostor.textureIndex * impostorCaptureAngles * 3 + i * 3);

			const RenderPassImage rp[] = {
				RenderPassImage::RenderTarget(
					&scene.impostorRenderTarget_Albedo_MSAA,
					RenderPassImage::LoadOp::CLEAR,
					RenderPassImage::StoreOp::STORE,
					ResourceState::RENDERTARGET,
					ResourceState::RENDERTARGET
				),
				RenderPassImage::RenderTarget(
					&scene.impostorRenderTarget_Normal_MSAA,
					RenderPassImage::LoadOp::CLEAR,
					RenderPassImage::StoreOp::STORE,
					ResourceState::RENDERTARGET,
					ResourceState::RENDERTARGET
				),
				RenderPassImage::RenderTarget(
					&scene.impostorRenderTarget_Surface_MSAA,
					RenderPassImage::LoadOp::CLEAR,
					RenderPassImage::StoreOp::STORE,
					ResourceState::RENDERTARGET,
					ResourceState::RENDERTARGET
				),
				RenderPassImage::Resolve(&scene.impostorRenderTarget_Albedo),
				RenderPassImage::Resolve(&scene.impostorRenderTarget_Normal),
				RenderPassImage::Resolve(&scene.impostorRenderTarget_Surface),
				RenderPassImage::DepthStencil(
					&scene.impostorDepthStencil,
					RenderPassImage::LoadOp::CLEAR,
					RenderPassImage::StoreOp::DONTCARE
				)
			};
			device->RenderPassBegin(rp, arraysize(rp), cmd);

			device->BindPipelineState(&PSO_captureimpostor, cmd);

			uint32_t first_subset = 0;
			uint32_t last_subset = 0;
			mesh.GetLODSubsetRange(0, first_subset, last_subset);
			for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
			{
				const MeshComponent::MeshSubset& subset = mesh.subsets[subsetIndex];
				if (subset.indexCount == 0)
				{
					continue;
				}

				ObjectPushConstants push;
				push.geometryIndex = mesh.geometryOffset + subsetIndex;
				push.materialIndex = subset.materialIndex;
				push.instances = -1;
				push.instance_offset = 0;
				push.wrapSamplerIndex = device->GetDescriptorIndex(wi::renderer::GetSampler(wi::enums::SAMPLER_OBJECTSHADER));
				push.clampSamplerIndex = device->GetDescriptorIndex(wi::renderer::GetSampler(wi::enums::SAMPLER_OBJECTSHADER_CLAMP));
				device->PushConstants(&push, sizeof(push), cmd);

				device->DrawIndexedInstanced(subset.indexCount, 1, subset.indexOffset, 0, 0, cmd);
			}

			device->RenderPassEnd(cmd);

			BlockCompress(scene.impostorRenderTarget_Albedo, scene.impostorArray, cmd, slice + 0);
			BlockCompress(scene.impostorRenderTarget_Normal, scene.impostorArray, cmd, slice + 1);
			BlockCompress(scene.impostorRenderTarget_Surface, scene.impostorArray, cmd, slice + 2);
		}

	}

	device->EventEnd(cmd);
}

void PaintDecals(const Scene& scene, CommandList cmd)
{
	if (paintdecals.empty())
		return;

	device->EventBegin("PaintDecals", cmd);

	BindCommonResources(cmd);

	for (auto& paint : paintdecals)
	{
		if (!scene.objects.Contains(paint.objectEntity))
			continue;
		const ObjectComponent& object = *scene.objects.GetComponent(paint.objectEntity);
		if (!scene.meshes.Contains(object.meshID))
			continue;
		const MeshComponent& mesh = *scene.meshes.GetComponent(object.meshID);

		PaintDecalCB cb = {};
		XMStoreFloat4x4(&cb.g_xPaintDecalMatrix, XMMatrixInverse(nullptr, XMLoadFloat4x4(&paint.decalMatrix)));
		cb.g_xPaintDecalTexture = device->GetDescriptorIndex(&paint.in_texture, SubresourceType::SRV);
		cb.g_xPaintDecalInstanceID = (uint)scene.objects.GetIndex(paint.objectEntity);
		cb.g_xPaintDecalSlopeBlendPower = paint.slopeBlendPower;

		device->BindPipelineState(&PSO_paintdecal, cmd);

		device->BindDynamicConstantBuffer(cb, CB_GETBINDSLOT(PaintDecalCB), cmd);

		device->BindIndexBuffer(&mesh.GetTopologyBuffer(), mesh.GetIndexFormat(), mesh.ib.offset, cmd); // GGMAX 3.159 (BR-0009 m1)

		Viewport vp;
		vp.width = (float)paint.out_texture.desc.width;
		vp.height = (float)paint.out_texture.desc.height;
		device->BindViewports(1, &vp, cmd);

		uint32_t indexOffset = ~0u;
		uint32_t indexCount = 0;

		uint32_t first_subset = 0;
		uint32_t last_subset = 0;
		mesh.GetLODSubsetRange(0, first_subset, last_subset);
		for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
		{
			indexOffset = std::min(indexOffset, mesh.subsets[subsetIndex].indexOffset);
			indexCount = std::max(indexCount, mesh.subsets[subsetIndex].indexCount);
		}

		RenderPassImage rp[] = {
			RenderPassImage::RenderTarget(&paint.out_texture)
		};
		device->RenderPassBegin(rp, arraysize(rp), cmd);

		device->DrawIndexed(indexCount, indexOffset, 0, cmd);

		device->RenderPassEnd(cmd);

		MIPGEN_OPTIONS mipopt;
		mipopt.preserve_coverage = true;
		GenerateMipChain(paint.out_texture, MIPGENFILTER_LINEAR, cmd, mipopt);
	}

	paintdecals.clear();

	device->EventEnd(cmd);
}

void CreateVXGIResources(VXGIResources& res, XMUINT2 resolution)
{
	TextureDesc desc;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;

	desc.width = resolution.x;
	desc.height = resolution.y;
	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.diffuse);
	device->SetName(&res.diffuse, "vxgi.diffuse");

	desc.width = resolution.x;
	desc.height = resolution.y;
	desc.format = Format::R16G16B16A16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.specular);
	device->SetName(&res.specular, "vxgi.specular");

	res.pre_clear = true;
}
void VXGI_Voxelize(
	const Visibility& vis,
	CommandList cmd
)
{
	if (!GetVXGIEnabled())
	{
		return;
	}

	device->EventBegin("VXGI - Voxelize", cmd);
	auto range = wi::profiler::BeginRangeGPU("VXGI - Voxelize", cmd);

	const Scene& scene = *vis.scene;
	const Scene::VXGI::ClipMap& clipmap = scene.vxgi.clipmaps[scene.vxgi.clipmap_to_update];

	AABB bbox;
	bbox.createFromHalfWidth(clipmap.center, clipmap.extents);

	renderQueue.init();
	for (size_t i = 0; i < scene.aabb_objects.size(); ++i)
	{
		const AABB& aabb = scene.aabb_objects[i];
		if (bbox.intersects(aabb))
		{
			const ObjectComponent& object = scene.objects[i];
			if (object.IsRenderable() && (scene.vxgi.clipmap_to_update < (VXGI_CLIPMAP_COUNT - object.cascadeMask)))
			{
				renderQueue.add(object.mesh_index, uint32_t(i), 0, object.sort_bits);
			}
		}
	}

	if (!renderQueue.empty())
	{
		BindCommonResources(cmd);

		VoxelizerCB cb;
		cb.offsetfromPrevFrame = clipmap.offsetfromPrevFrame;
		cb.clipmap_index = scene.vxgi.clipmap_to_update;
		device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_VOXELIZER, cmd);

		if (scene.vxgi.pre_clear)
		{
			device->EventBegin("Pre Clear", cmd);
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&scene.vxgi.render_atomic, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&scene.vxgi.prev_radiance, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&scene.vxgi.radiance, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&scene.vxgi.sdf, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&scene.vxgi.sdf_temp, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
			device->ClearUAV(&scene.vxgi.prev_radiance, 0, cmd);
			device->ClearUAV(&scene.vxgi.radiance, 0, cmd);
			device->ClearUAV(&scene.vxgi.sdf, 0, cmd);
			device->ClearUAV(&scene.vxgi.sdf_temp, 0, cmd);
			device->ClearUAV(&scene.vxgi.render_atomic, 0, cmd);
			scene.vxgi.pre_clear = false;

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Memory(&scene.vxgi.render_atomic),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
			device->EventEnd(cmd);
		}
		else
		{
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&scene.vxgi.render_atomic, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&scene.vxgi.prev_radiance, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&scene.vxgi.sdf, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&scene.vxgi.sdf_temp, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
			device->EventBegin("Atomic Clear", cmd);
			device->ClearUAV(&scene.vxgi.render_atomic, 0, cmd);
			device->EventEnd(cmd);

			device->EventBegin("Offset Previous Voxels", cmd);
			device->BindComputeShader(&shaders[CSTYPE_VXGI_OFFSETPREV], cmd);
			device->BindResource(&scene.vxgi.radiance, 0, cmd);
			device->BindUAV(&scene.vxgi.prev_radiance, 0, cmd);

			device->Dispatch(scene.vxgi.res / 8, scene.vxgi.res / 8, scene.vxgi.res / 8, cmd);

			device->EventEnd(cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Memory(&scene.vxgi.render_atomic),
					GPUBarrier::Image(&scene.vxgi.radiance, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}

		{
			device->EventBegin("Voxelize", cmd);

			Viewport vp;
			vp.width = (float)scene.vxgi.res;
			vp.height = (float)scene.vxgi.res;
			device->BindViewports(1, &vp, cmd);

			device->BindResource(&scene.vxgi.prev_radiance, 0, cmd);
			device->BindUAV(&scene.vxgi.render_atomic, 0, cmd);

			device->RenderPassBegin(nullptr, 0, cmd, RenderPassFlags::ALLOW_UAV_WRITES);
#ifdef VOXELIZATION_GEOMETRY_SHADER_ENABLED
			const uint32_t frustum_count = 1; // axis will be selected by geometry shader
#else
			const uint32_t frustum_count = 3; // just used to replicate 3 times for main axes, but not with real frustums
#endif // VOXELIZATION_GEOMETRY_SHADER_ENABLED
			RenderMeshes(vis, renderQueue, RENDERPASS_VOXELIZE, FILTER_OPAQUE, cmd, 0, frustum_count);
			device->RenderPassEnd(cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&scene.vxgi.render_atomic, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
					GPUBarrier::Image(&scene.vxgi.prev_radiance, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
		}

		{
			device->EventBegin("Temporal Blend Voxels", cmd);
			device->BindComputeShader(&shaders[CSTYPE_VXGI_TEMPORAL], cmd);
			device->BindResource(&scene.vxgi.prev_radiance, 0, cmd);
			device->BindResource(&scene.vxgi.render_atomic, 1, cmd);
			device->BindUAV(&scene.vxgi.radiance, 0, cmd);
			device->BindUAV(&scene.vxgi.sdf, 1, cmd);

			device->Dispatch(scene.vxgi.res / 8, scene.vxgi.res / 8, scene.vxgi.res / 8, cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&scene.vxgi.sdf, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
					GPUBarrier::Image(&scene.vxgi.radiance, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
			device->EventEnd(cmd);
		}

		{
			device->EventBegin("SDF Jump Flood", cmd);
			device->BindComputeShader(&shaders[CSTYPE_VXGI_SDF_JUMPFLOOD], cmd);

			const Texture* _write = &scene.vxgi.sdf_temp;
			const Texture* _read = &scene.vxgi.sdf;

			int passcount = (int)std::ceil(std::log2((float)scene.vxgi.res));
			for (int i = 0; i < passcount; ++i)
			{
				float jump_size = std::pow(2.0f, float(passcount - i - 1));
				device->PushConstants(&jump_size, sizeof(jump_size), cmd);

				device->BindUAV(_write, 0, cmd);
				device->BindResource(_read, 0, cmd);

				device->Dispatch(scene.vxgi.res / 8, scene.vxgi.res / 8, scene.vxgi.res / 8, cmd);

				if (i < (passcount - 1))
				{
					{
						GPUBarrier barriers[] = {
							GPUBarrier::Image(_write, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
							GPUBarrier::Image(_read, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
						};
						device->Barrier(barriers, arraysize(barriers), cmd);
					}
					std::swap(_read, _write);
				}
			}

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(_write, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			device->EventEnd(cmd);
		}
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void VXGI_Resolve(
	const VXGIResources& res,
	const Scene& scene,
	Texture texture_lineardepth,
	CommandList cmd
)
{
	if (!GetVXGIEnabled() || !scene.vxgi.radiance.IsValid())
	{
		return;
	}

	device->EventBegin("VXGI - Resolve", cmd);
	auto range = wi::profiler::BeginRangeGPU("VXGI - Resolve", cmd);

	BindCommonResources(cmd);

	if (res.pre_clear)
	{
		res.pre_clear = false;
		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.diffuse, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.specular, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
		device->ClearUAV(&res.diffuse, 0, cmd);
		device->ClearUAV(&res.specular, 0, cmd);
		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.diffuse, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Image(&res.specular, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.diffuse, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.specular, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	{
		device->EventBegin("Diffuse", cmd);
		device->BindComputeShader(&shaders[CSTYPE_VXGI_RESOLVE_DIFFUSE], cmd);

		PostProcess postprocess;
		device->BindUAV(&res.diffuse, 0, cmd);
		postprocess.resolution.x = res.diffuse.desc.width;
		postprocess.resolution.y = res.diffuse.desc.height;
		postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
		postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		uint2 dispatch_dim;
		dispatch_dim.x = postprocess.resolution.x;
		dispatch_dim.y = postprocess.resolution.y;

		device->Dispatch((dispatch_dim.x + 7u) / 8u, (dispatch_dim.y + 7u) / 8u, 1, cmd);

		device->EventEnd(cmd);
	}

	if(VXGI_REFLECTIONS_ENABLED)
	{
		device->EventBegin("Specular", cmd);
		device->BindComputeShader(&shaders[CSTYPE_VXGI_RESOLVE_SPECULAR], cmd);

		PostProcess postprocess;
		device->BindUAV(&res.specular, 0, cmd);
		postprocess.resolution.x = res.specular.desc.width;
		postprocess.resolution.y = res.specular.desc.height;
		postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
		postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		uint2 dispatch_dim;
		dispatch_dim.x = postprocess.resolution.x;
		dispatch_dim.y = postprocess.resolution.y;

		device->Dispatch((dispatch_dim.x + 7u) / 8u, (dispatch_dim.y + 7u) / 8u, 1, cmd);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.diffuse, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
			GPUBarrier::Image(&res.specular, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

void CreateTiledLightResources(TiledLightResources& res, XMUINT2 resolution)
{
	res.tileCount = GetEntityCullingTileCount(resolution);

	GPUBufferDesc bd;
	bd.stride = sizeof(uint);
	bd.size = res.tileCount.x * res.tileCount.y * bd.stride * SHADER_ENTITY_TILE_BUCKET_COUNT * 2; // *2: opaque and transparent arrays
	bd.usage = Usage::DEFAULT;
	bd.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
	bd.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
	device->CreateBuffer(&bd, nullptr, &res.entityTiles);
	device->SetName(&res.entityTiles, "entityTiles");
}
void ComputeTiledLightCulling(
	const TiledLightResources& res,
	const Visibility& vis,
	const Texture& debugUAV,
	CommandList cmd
)
{
	auto range = wi::profiler::BeginRangeGPU("Entity Culling", cmd);

	device->Barrier(GPUBarrier::Buffer(&res.entityTiles, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS), cmd);

	if (
		vis.visibleLights.empty() &&
		vis.visibleDecals.empty() &&
		vis.visibleEnvProbes.empty()
		)
	{
		device->EventBegin("Tiled Entity Clear Only", cmd);
		device->ClearUAV(&res.entityTiles, 0, cmd);
		device->Barrier(GPUBarrier::Buffer(&res.entityTiles, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE), cmd);
		device->EventEnd(cmd);
		wi::profiler::EndRange(range);
		return;
	}

	BindCommonResources(cmd);

	device->EventBegin("Entity Culling", cmd);

	if (GetDebugLightCulling() && debugUAV.IsValid())
	{
		device->BindComputeShader(&shaders[GetAdvancedLightCulling() ? CSTYPE_LIGHTCULLING_ADVANCED_DEBUG : CSTYPE_LIGHTCULLING_DEBUG], cmd);
		device->BindUAV(&debugUAV, 3, cmd);
	}
	else
	{
		device->BindComputeShader(&shaders[GetAdvancedLightCulling() ? CSTYPE_LIGHTCULLING_ADVANCED : CSTYPE_LIGHTCULLING], cmd);
	}

	device->BindUAV(&res.entityTiles, 0, cmd);

	// GGMAX BR-0034 part A: only the main view of the scene whose entity array was snapshotted THIS frame feeds back.
	const uint32_t ggSeenIdx = device->GetBufferIndex();
	GGLightSeenSnap& ggSnap = ggLightSeenSnap[ggSeenIdx];
	const bool ggSeenMain = (vis.flags & Visibility::ALLOW_SHADOW_ATLAS_PACKING) && ggLightSeenBuffer.IsValid()
		&& ggSnap.scene == vis.scene && ggSnap.frame == device->GetFrameCount() && !ggSnap.dispatched;
	if (ggSeenMain)
	{
		device->ClearUAV(&ggLightSeenBuffer, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&ggLightSeenBuffer), cmd);
		device->BindUAV(&ggLightSeenBuffer, 1, cmd);
	}
	else
	{
		device->BindUAV(&ggLightSeenScratch, 1, cmd);
	}

	device->Dispatch(res.tileCount.x, res.tileCount.y, 1, cmd);

	device->Barrier(GPUBarrier::Buffer(&res.entityTiles, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE), cmd);

	if (ggSeenMain)
	{
		device->Barrier(GPUBarrier::Buffer(&ggLightSeenBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::COPY_SRC), cmd);
		device->CopyResource(&ggLightSeenReadback[ggSeenIdx], &ggLightSeenBuffer, cmd);
		device->Barrier(GPUBarrier::Buffer(&ggLightSeenBuffer, ResourceState::COPY_SRC, ResourceState::UNORDERED_ACCESS), cmd);
		ggSnap.dispatched = true;
	}
	else
	{
		device->Barrier(GPUBarrier::Memory(&ggLightSeenScratch), cmd); // scratch is written by every non-main view
	}

	device->EventEnd(cmd);

	// Unbind from UAV slots:
	GPUResource empty;
	const GPUResource* uavs[] = {
		&empty,
		&empty, // GGMAX BR-0034 part A: lightSeen
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	wi::profiler::EndRange(range);
}


void ResolveMSAADepthBuffer(const Texture& dst, const Texture& src, CommandList cmd)
{
	device->EventBegin("ResolveMSAADepthBuffer", cmd);

	device->BindResource(&src, 0, cmd);
	device->BindUAV(&dst, 0, cmd);

	device->Barrier(GPUBarrier::Image(&dst, dst.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->ClearUAV(&dst, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&dst), cmd);

	const TextureDesc& desc = src.GetDesc();

	device->BindComputeShader(&shaders[CSTYPE_RESOLVEMSAADEPTHSTENCIL], cmd);
	device->Dispatch((desc.width + 7) / 8, (desc.height + 7) / 8, 1, cmd);

	device->Barrier(GPUBarrier::Image(&dst, ResourceState::UNORDERED_ACCESS, dst.desc.layout), cmd);

	device->EventEnd(cmd);
}
void DownsampleDepthBuffer(const Texture& src, CommandList cmd)
{
	device->EventBegin("DownsampleDepthBuffer", cmd);

	device->BindPipelineState(&PSO_downsampledepthbuffer, cmd);

	device->BindResource(&src, 0, cmd);

	device->Draw(3, 0, cmd);


	device->EventEnd(cmd);
}

void GenerateMipChain(const Texture& texture, MIPGENFILTER filter, CommandList cmd, const MIPGEN_OPTIONS& options)
{
	if (!texture.IsValid())
	{
		assert(0);
		return;
	}

	TextureDesc desc = texture.GetDesc();

	if (desc.mip_levels < 2)
	{
		assert(0);
		return;
	}

	MipgenPushConstants mipgen = {};

	if (options.preserve_coverage)
	{
		mipgen.mipgen_options |= MIPGEN_OPTION_BIT_PRESERVE_COVERAGE;
	}
	if (IsFormatSRGB(desc.format))
	{
		mipgen.mipgen_options |= MIPGEN_OPTION_BIT_SRGB;
	}

	if (desc.type == TextureDesc::Type::TEXTURE_1D)
	{
		assert(0); // not implemented
	}
	else if (desc.type == TextureDesc::Type::TEXTURE_2D)
	{

		if (has_flag(desc.misc_flags, ResourceMiscFlag::TEXTURECUBE))
		{

			if (desc.array_size > 6)
			{
				// Cubearray
				assert(options.arrayIndex >= 0 && "You should only filter a specific cube in the array for now, so provide its index!");

				switch (filter)
				{
				case MIPGENFILTER_POINT:
					device->EventBegin("GenerateMipChain CubeArray - PointFilter", cmd);
					device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAINCUBEARRAY_FLOAT4], cmd);
					mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_POINT_CLAMP]);
					break;
				case MIPGENFILTER_LINEAR:
					device->EventBegin("GenerateMipChain CubeArray - LinearFilter", cmd);
					device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAINCUBEARRAY_FLOAT4], cmd);
					mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_LINEAR_CLAMP]);
					break;
				default:
					assert(0);
					break;
				}

				for (uint32_t i = 0; i < desc.mip_levels - 1; ++i)
				{
					{
						GPUBarrier barriers[] = {
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, options.arrayIndex * 6 + 0),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, options.arrayIndex * 6 + 1),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, options.arrayIndex * 6 + 2),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, options.arrayIndex * 6 + 3),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, options.arrayIndex * 6 + 4),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, options.arrayIndex * 6 + 5),
						};
						device->Barrier(barriers, arraysize(barriers), cmd);
					}

					mipgen.texture_output = device->GetDescriptorIndex(&texture, SubresourceType::UAV, i + 1);
					mipgen.texture_input = device->GetDescriptorIndex(&texture, SubresourceType::SRV, i);
					desc.width = std::max(1u, desc.width / 2);
					desc.height = std::max(1u, desc.height / 2);

					mipgen.outputResolution.x = desc.width;
					mipgen.outputResolution.y = desc.height;
					mipgen.outputResolution_rcp.x = 1.0f / mipgen.outputResolution.x;
					mipgen.outputResolution_rcp.y = 1.0f / mipgen.outputResolution.y;
					mipgen.arrayIndex = options.arrayIndex;
					device->PushConstants(&mipgen, sizeof(mipgen), cmd);

					device->Dispatch(
						std::max(1u, (desc.width + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE),
						std::max(1u, (desc.height + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE),
						6,
						cmd);

					{
						GPUBarrier barriers[] = {
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, options.arrayIndex * 6 + 0),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, options.arrayIndex * 6 + 1),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, options.arrayIndex * 6 + 2),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, options.arrayIndex * 6 + 3),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, options.arrayIndex * 6 + 4),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, options.arrayIndex * 6 + 5),
						};
						device->Barrier(barriers, arraysize(barriers), cmd);
					}
				}
			}
			else
			{
				// Cubemap
				switch (filter)
				{
				case MIPGENFILTER_POINT:
					device->EventBegin("GenerateMipChain Cube - PointFilter", cmd);
					device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAINCUBE_FLOAT4], cmd);
					mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_POINT_CLAMP]);
					break;
				case MIPGENFILTER_LINEAR:
					device->EventBegin("GenerateMipChain Cube - LinearFilter", cmd);
					device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAINCUBE_FLOAT4], cmd);
					mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_LINEAR_CLAMP]);
					break;
				default:
					assert(0); // not implemented
					break;
				}

				for (uint32_t i = 0; i < desc.mip_levels - 1; ++i)
				{
					{
						GPUBarrier barriers[] = {
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, 0),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, 1),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, 2),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, 3),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, 4),
							GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1, 5),
						};
						device->Barrier(barriers, arraysize(barriers), cmd);
					}

					mipgen.texture_output = device->GetDescriptorIndex(&texture, SubresourceType::UAV, i + 1);
					mipgen.texture_input = device->GetDescriptorIndex(&texture, SubresourceType::SRV, i);
					desc.width = std::max(1u, desc.width / 2);
					desc.height = std::max(1u, desc.height / 2);

					mipgen.outputResolution.x = desc.width;
					mipgen.outputResolution.y = desc.height;
					mipgen.outputResolution_rcp.x = 1.0f / mipgen.outputResolution.x;
					mipgen.outputResolution_rcp.y = 1.0f / mipgen.outputResolution.y;
					mipgen.arrayIndex = 0;
					device->PushConstants(&mipgen, sizeof(mipgen), cmd);

					device->Dispatch(
						std::max(1u, (desc.width + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE),
						std::max(1u, (desc.height + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE),
						6,
						cmd);

					{
						GPUBarrier barriers[] = {
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, 0),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, 1),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, 2),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, 3),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, 4),
							GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1, 5),
						};
						device->Barrier(barriers, arraysize(barriers), cmd);
					}
				}
			}

		}
		else
		{
			// Texture
			switch (filter)
			{
			case MIPGENFILTER_POINT:
				device->EventBegin("GenerateMipChain 2D - PointFilter", cmd);
				device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAIN2D_FLOAT4], cmd);
				mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_POINT_CLAMP]);
				break;
			case MIPGENFILTER_LINEAR:
				device->EventBegin("GenerateMipChain 2D - LinearFilter", cmd);
				device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAIN2D_FLOAT4], cmd);
				mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_LINEAR_CLAMP]);
				break;
			case MIPGENFILTER_GAUSSIAN:
			{
				assert(options.gaussian_temp != nullptr); // needed for separate filter!
				device->EventBegin("GenerateMipChain 2D - GaussianFilter", cmd);
				// Gaussian filter is a bit different as we do it in a separable way:
				for (uint32_t i = 0; i < desc.mip_levels - 1; ++i)
				{
					Postprocess_Blur_Gaussian(texture, *options.gaussian_temp, texture, cmd, i, i + 1 , options.wide_gauss);
				}
				device->EventEnd(cmd);
				return;
			}
				break;
			default:
				assert(0);
				break;
			}

			for (uint32_t i = 0; i < desc.mip_levels - 1; ++i)
			{
				device->Barrier(GPUBarrier::Image(&texture, texture.desc.layout, ResourceState::UNORDERED_ACCESS, i + 1), cmd);

				mipgen.texture_output = device->GetDescriptorIndex(&texture, SubresourceType::UAV, i + 1);
				mipgen.texture_input = device->GetDescriptorIndex(&texture, SubresourceType::SRV, i);
				desc.width = std::max(1u, desc.width / 2);
				desc.height = std::max(1u, desc.height / 2);

				mipgen.outputResolution.x = desc.width;
				mipgen.outputResolution.y = desc.height;
				mipgen.outputResolution_rcp.x = 1.0f / mipgen.outputResolution.x;
				mipgen.outputResolution_rcp.y = 1.0f / mipgen.outputResolution.y;
				mipgen.arrayIndex = options.arrayIndex >= 0 ? (uint)options.arrayIndex : 0;
				device->PushConstants(&mipgen, sizeof(mipgen), cmd);

				device->Dispatch(
					std::max(1u, (desc.width + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE),
					std::max(1u, (desc.height + GENERATEMIPCHAIN_2D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_2D_BLOCK_SIZE),
					1,
					cmd
				);

				device->Barrier(GPUBarrier::Image(&texture, ResourceState::UNORDERED_ACCESS, texture.desc.layout, i + 1), cmd);
			}
		}


		device->EventEnd(cmd);
	}
	else if (desc.type == TextureDesc::Type::TEXTURE_3D)
	{
		switch (filter)
		{
		case MIPGENFILTER_POINT:
			device->EventBegin("GenerateMipChain 3D - PointFilter", cmd);
			device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAIN3D_FLOAT4], cmd);
			mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_POINT_CLAMP]);
			break;
		case MIPGENFILTER_LINEAR:
			device->EventBegin("GenerateMipChain 3D - LinearFilter", cmd);
			device->BindComputeShader(&shaders[CSTYPE_GENERATEMIPCHAIN3D_FLOAT4], cmd);
			mipgen.sampler_index = device->GetDescriptorIndex(&samplers[SAMPLER_LINEAR_CLAMP]);
			break;
		default:
			assert(0); // not implemented
			break;
		}

		for (uint32_t i = 0; i < desc.mip_levels - 1; ++i)
		{
			mipgen.texture_output = device->GetDescriptorIndex(&texture, SubresourceType::UAV, i + 1);
			mipgen.texture_input = device->GetDescriptorIndex(&texture, SubresourceType::SRV, i);
			desc.width = std::max(1u, desc.width / 2);
			desc.height = std::max(1u, desc.height / 2);
			desc.depth = std::max(1u, desc.depth / 2);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&texture,texture.desc.layout,ResourceState::UNORDERED_ACCESS,i + 1),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			mipgen.outputResolution.x = desc.width;
			mipgen.outputResolution.y = desc.height;
			mipgen.outputResolution.z = desc.depth;
			mipgen.outputResolution_rcp.x = 1.0f / mipgen.outputResolution.x;
			mipgen.outputResolution_rcp.y = 1.0f / mipgen.outputResolution.y;
			mipgen.outputResolution_rcp.z = 1.0f / mipgen.outputResolution.z;
			mipgen.arrayIndex = options.arrayIndex >= 0 ? (uint)options.arrayIndex : 0;
			mipgen.mipgen_options = 0;
			device->PushConstants(&mipgen, sizeof(mipgen), cmd);

			device->Dispatch(
				std::max(1u, (desc.width + GENERATEMIPCHAIN_3D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_3D_BLOCK_SIZE),
				std::max(1u, (desc.height + GENERATEMIPCHAIN_3D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_3D_BLOCK_SIZE),
				std::max(1u, (desc.depth + GENERATEMIPCHAIN_3D_BLOCK_SIZE - 1) / GENERATEMIPCHAIN_3D_BLOCK_SIZE),
				cmd);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&texture,ResourceState::UNORDERED_ACCESS,texture.desc.layout,i + 1),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}


		device->EventEnd(cmd);
	}
	else
	{
		assert(0);
	}
}

void BlockCompress(const Texture& texture_src, const Texture& texture_bc, CommandList cmd, uint32_t dst_slice_offset)
{
	const uint32_t block_size = GetFormatBlockSize(texture_bc.desc.format);
	TextureDesc desc;
	desc.width = std::max(1u, (texture_bc.desc.width + block_size - 1) / block_size);
	desc.height = std::max(1u, (texture_bc.desc.height + block_size - 1) / block_size);
	desc.bind_flags = BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::UNORDERED_ACCESS;

	Texture bc_raw_dest;
	{
		// Find a raw block texture that will fit the request:
		static std::mutex locker;
		std::scoped_lock lock(locker);
		static Texture bc_raw_uint2;
		static Texture bc_raw_uint4;
		static Texture bc_raw_uint4_cubemap;
		Texture* bc_raw = nullptr;
		switch (texture_bc.desc.format)
		{
		case Format::BC1_UNORM:
		case Format::BC1_UNORM_SRGB:
			desc.format = Format::R32G32_UINT;
			bc_raw = &bc_raw_uint2;
			device->BindComputeShader(&shaders[CSTYPE_BLOCKCOMPRESS_BC1], cmd);
			device->EventBegin("BlockCompress - BC1", cmd);
			break;
		case Format::BC3_UNORM:
		case Format::BC3_UNORM_SRGB:
			desc.format = Format::R32G32B32A32_UINT;
			bc_raw = &bc_raw_uint4;
			device->BindComputeShader(&shaders[CSTYPE_BLOCKCOMPRESS_BC3], cmd);
			device->EventBegin("BlockCompress - BC3", cmd);
			break;
		case Format::BC4_UNORM:
			desc.format = Format::R32G32_UINT;
			bc_raw = &bc_raw_uint2;
			device->BindComputeShader(&shaders[CSTYPE_BLOCKCOMPRESS_BC4], cmd);
			device->EventBegin("BlockCompress - BC4", cmd);
			break;
		case Format::BC5_UNORM:
			desc.format = Format::R32G32B32A32_UINT;
			bc_raw = &bc_raw_uint4;
			device->BindComputeShader(&shaders[CSTYPE_BLOCKCOMPRESS_BC5], cmd);
			device->EventBegin("BlockCompress - BC5", cmd);
			break;
		case Format::BC6H_UF16:
			desc.format = Format::R32G32B32A32_UINT;
			if (has_flag(texture_src.desc.misc_flags, ResourceMiscFlag::TEXTURECUBE))
			{
				bc_raw = &bc_raw_uint4_cubemap;
				device->BindComputeShader(&shaders[CSTYPE_BLOCKCOMPRESS_BC6H_CUBEMAP], cmd);
				device->EventBegin("BlockCompress - BC6H - Cubemap", cmd);
				desc.array_size = texture_src.desc.array_size; // src array size not dst!!
			}
			else
			{
				bc_raw = &bc_raw_uint4;
				device->BindComputeShader(&shaders[CSTYPE_BLOCKCOMPRESS_BC6H], cmd);
				device->EventBegin("BlockCompress - BC6H", cmd);
			}
			break;
		default:
			assert(0); // not supported
			return;
		}

		if (!bc_raw->IsValid() || bc_raw->desc.width < desc.width || bc_raw->desc.height < desc.height || bc_raw->desc.array_size < desc.array_size)
		{
			TextureDesc bc_raw_desc = desc;
			bc_raw_desc.width = std::max(64u, bc_raw_desc.width);
			bc_raw_desc.height = std::max(64u, bc_raw_desc.height);
			bc_raw_desc.width = std::max(bc_raw->desc.width, bc_raw_desc.width);
			bc_raw_desc.height = std::max(bc_raw->desc.height, bc_raw_desc.height);
			bc_raw_desc.width = wi::math::GetNextPowerOfTwo(bc_raw_desc.width);
			bc_raw_desc.height = wi::math::GetNextPowerOfTwo(bc_raw_desc.height);
			device->CreateTexture(&bc_raw_desc, nullptr, bc_raw);
			device->SetName(bc_raw, "bc_raw");

			device->ClearUAV(bc_raw, 0, cmd);
			device->Barrier(GPUBarrier::Memory(bc_raw), cmd);

			std::string info;
			info += "BlockCompress created a new raw block texture to fit request: " + std::string(GetFormatString(texture_bc.desc.format)) + " (" + std::to_string(texture_bc.desc.width) + ", " + std::to_string(texture_bc.desc.height) + ")";
			info += "\n\tFormat = ";
			info += GetFormatString(bc_raw_desc.format);
			info += "\n\tResolution = " + std::to_string(bc_raw_desc.width) + " * " + std::to_string(bc_raw_desc.height);
			info += "\n\tArray Size = " + std::to_string(bc_raw_desc.array_size);
			size_t total_size = 0;
			total_size += ComputeTextureMemorySizeInBytes(bc_raw_desc);
			info += "\n\tMemory = " + wi::helper::GetMemorySizeText(total_size) + "\n";
			wi::backlog::post(info);
		}

		bc_raw_dest = *bc_raw;
	}

	for (uint32_t mip = 0; mip < texture_bc.desc.mip_levels; ++mip)
	{
		const uint32_t src_width = std::max(1u, texture_bc.desc.width >> mip);
		const uint32_t src_height = std::max(1u, texture_bc.desc.height >> mip);
		const uint32_t dst_width = (src_width + block_size - 1) / block_size;
		const uint32_t dst_height = (src_height + block_size - 1) / block_size;
		device->BindResource(&texture_src, 0, cmd, texture_src.desc.mip_levels == 1 ? -1 : mip);
		device->BindUAV(&bc_raw_dest, 0, cmd);
		device->Dispatch((dst_width + 7u) / 8u, (dst_height + 7u) / 8u, desc.array_size, cmd);

		GPUBarrier barriers[] = {
			GPUBarrier::Image(&bc_raw_dest, ResourceState::UNORDERED_ACCESS, ResourceState::COPY_SRC),
			GPUBarrier::Image(&texture_bc, texture_bc.desc.layout, ResourceState::COPY_DST),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);

		for (uint32_t slice = 0; slice < desc.array_size; ++slice)
		{
			Box box;
			box.left = 0;
			box.right = dst_width;
			box.top = 0;
			box.bottom = dst_height;
			box.front = 0;
			box.back = 1;

			device->CopyTexture(
				&texture_bc, 0, 0, 0, mip, dst_slice_offset + slice,
				&bc_raw_dest, 0, slice,
				cmd,
				&box
			);
		}

		for (int i = 0; i < arraysize(barriers); ++i)
		{
			std::swap(barriers[i].image.layout_before, barriers[i].image.layout_after);
		}
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventEnd(cmd);
}

void CopyTexture2D(const Texture& dst, int DstMIP, int DstX, int DstY, const Texture& src, int SrcMIP, int SrcX, int SrcY, CommandList cmd, BORDEREXPANDSTYLE borderExpand, bool srgb_convert)
{
	const TextureDesc& desc_dst = dst.GetDesc();
	const TextureDesc& desc_src = src.GetDesc();

	assert(has_flag(desc_dst.bind_flags, BindFlag::UNORDERED_ACCESS));
	assert(has_flag(desc_src.bind_flags, BindFlag::SHADER_RESOURCE));

	if (borderExpand == BORDEREXPAND_DISABLE)
	{
		device->EventBegin("CopyTexture_FLOAT4", cmd);
		device->BindComputeShader(&shaders[CSTYPE_COPYTEXTURE2D_FLOAT4], cmd);
	}
	else
	{
		device->EventBegin("CopyTexture_BORDEREXPAND_FLOAT4", cmd);
		device->BindComputeShader(&shaders[CSTYPE_COPYTEXTURE2D_FLOAT4_BORDEREXPAND], cmd);
	}

	CopyTextureCB cb;
	cb.xCopyDst.x = DstX;
	cb.xCopyDst.y = DstY;
	cb.xCopySrc.x = SrcX;
	cb.xCopySrc.y = SrcY;
	cb.xCopySrcSize.x = desc_src.width >> SrcMIP;
	cb.xCopySrcSize.y = desc_src.height >> SrcMIP;
	cb.xCopySrcMIP = SrcMIP;
	cb.xCopyFlags = 0;
	if (borderExpand == BORDEREXPAND_WRAP)
	{
		cb.xCopyFlags |= COPY_TEXTURE_WRAP;
	}
	if (srgb_convert)
	{
		cb.xCopyFlags |= COPY_TEXTURE_SRGB;
	}
	device->PushConstants(&cb, sizeof(cb), cmd);

	device->BindResource(&src, 0, cmd);

	device->BindUAV(&dst, 0, cmd, DstMIP);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&dst,dst.desc.layout,ResourceState::UNORDERED_ACCESS, DstMIP),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	XMUINT2 copy_dim = XMUINT2(
		std::min((uint32_t)cb.xCopySrcSize.x, uint32_t((desc_dst.width - DstX) >> DstMIP)),
		std::min((uint32_t)cb.xCopySrcSize.y, uint32_t((desc_dst.height - DstY) >> DstMIP))
	);
	device->Dispatch((copy_dim.x + 7) / 8, (copy_dim.y + 7) / 8, 1, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&dst,ResourceState::UNORDERED_ACCESS,dst.desc.layout, DstMIP),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventEnd(cmd);
}


void RayTraceScene(
	const Scene& scene,
	const Texture& output,
	int accumulation_sample,
	CommandList cmd,
	const Texture* output_albedo,
	const Texture* output_normal,
	const Texture* output_depth,
	const Texture* output_stencil,
	const Texture* output_depth_stencil,
	const Texture* output_primitiveID
)
{
	if (!scene.TLAS.IsValid() && !scene.BVH.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	device->EventBegin("RayTraceScene", cmd);
	auto range = wi::profiler::BeginRangeGPU("RayTraceScene", cmd);

	const TextureDesc& desc = output.GetDesc();

	BindCommonResources(cmd);

	const XMFLOAT4& halton = wi::math::GetHaltonSequence(accumulation_sample);
	RaytracingCB cb = {};
	cb.xTracePixelOffset = XMFLOAT2(halton.x, halton.y);
	cb.xTraceAccumulationFactor = 1.0f / ((float)accumulation_sample + 1.0f);
	cb.xTraceResolution.x = desc.width;
	cb.xTraceResolution.y = desc.height;
	cb.xTraceResolution_rcp.x = 1.0f / cb.xTraceResolution.x;
	cb.xTraceResolution_rcp.y = 1.0f / cb.xTraceResolution.y;
	cb.xTraceUserData.x = raytraceBounceCount;
	uint8_t instanceInclusionMask = 0xFF;
	cb.xTraceUserData.y = instanceInclusionMask;
	cb.xTraceSampleIndex = (uint32_t)accumulation_sample;
	device->BindDynamicConstantBuffer(cb, CB_GETBINDSLOT(RaytracingCB), cmd);

	device->BindComputeShader(&shaders[CSTYPE_RAYTRACE], cmd);

	GPUResource nullUAV;
	const GPUResource* uavs[] = {
		&output,
		&nullUAV,
		&nullUAV,
		&nullUAV,
		&nullUAV,
		&nullUAV,
		&nullUAV,
		&nullUAV,
		&nullUAV,
		&nullUAV,
		& nullUAV,
		&nullUAV,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	PushBarrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS));

	if (output_albedo != nullptr)
	{
		device->BindUAV(output_albedo, 1, cmd);
	}
	if (output_normal != nullptr)
	{
		device->BindUAV(output_normal, 2, cmd);
	}
	if (output_depth != nullptr)
	{
		device->BindUAV(output_depth, 3, cmd);
	}
	if (output_stencil != nullptr)
	{
		device->BindUAV(output_stencil, 4, cmd);
	}
	if (output_primitiveID != nullptr)
	{
		device->BindUAV(output_primitiveID, 5, cmd);
		PushBarrier(GPUBarrier::Image(output_primitiveID, output_primitiveID->desc.layout, ResourceState::UNORDERED_ACCESS));
	}
	FlushBarriers(cmd);

	if (accumulation_sample == 0)
	{
		device->ClearUAV(&output, 0, cmd);
		PushBarrier(GPUBarrier::Memory(&output));
		if (output_albedo != nullptr)
		{
			device->ClearUAV(output_albedo, 0, cmd);
			PushBarrier(GPUBarrier::Memory(output_albedo));
		}
		if (output_normal != nullptr)
		{
			device->ClearUAV(output_normal, 0, cmd);
			PushBarrier(GPUBarrier::Memory(output_normal));
		}
		if (output_depth != nullptr)
		{
			device->ClearUAV(output_depth, 0, cmd);
			PushBarrier(GPUBarrier::Memory(output_depth));
		}
		if (output_stencil != nullptr)
		{
			device->ClearUAV(output_stencil, 0, cmd);
			PushBarrier(GPUBarrier::Memory(output_stencil));
		}
		if (output_primitiveID != nullptr)
		{
			device->ClearUAV(output_primitiveID, 0, cmd);
			PushBarrier(GPUBarrier::Memory(output_primitiveID));
		}
		FlushBarriers(cmd);
	}

	device->Dispatch(
		(desc.width + RAYTRACING_LAUNCH_BLOCKSIZE - 1) / RAYTRACING_LAUNCH_BLOCKSIZE,
		(desc.height + RAYTRACING_LAUNCH_BLOCKSIZE - 1) / RAYTRACING_LAUNCH_BLOCKSIZE,
		1,
		cmd
	);

	if (output_primitiveID != nullptr)
	{
		PushBarrier(GPUBarrier::Image(output_primitiveID, ResourceState::UNORDERED_ACCESS, output_primitiveID->desc.layout));
	}

	PushBarrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout));
	FlushBarriers(cmd);

	if (output_depth_stencil != nullptr)
	{
		CopyDepthStencil(
			output_depth,
			output_stencil,
			*output_depth_stencil,
			cmd,
			0xFF
		);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd); // RayTraceScene
}
void RayTraceSceneBVH(const Scene& scene, CommandList cmd)
{
	if (!scene.BVH.IsValid())
		return;
	device->EventBegin("RayTraceSceneBVH", cmd);
	device->BindPipelineState(&PSO_debug[DEBUGRENDERING_RAYTRACE_BVH], cmd);
	device->Draw(3, 0, cmd);
	device->EventEnd(cmd);
}

void RefreshLightmaps(const Scene& scene, CommandList cmd)
{
	if (!scene.IsLightmapUpdateRequested())
		return;
	if (!scene.TLAS.IsValid() && !scene.BVH.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	const uint32_t lightmap_request_count = scene.lightmap_request_allocator.load();

	auto range = wi::profiler::BeginRangeGPU("Lightmap Processing", cmd);

	BindCommonResources(cmd);

	// Scan for max allocation, to avoid multiple allocations in loop (because dealloc is deferred for multiple frames, it could introduce overallocation):
	uint32_t max_width = 0;
	uint32_t max_height = 0;
	for (uint32_t requestIndex = 0; requestIndex < lightmap_request_count; ++requestIndex)
	{
		uint32_t objectIndex = *(scene.lightmap_requests.data() + requestIndex);
		const ObjectComponent& object = scene.objects[objectIndex];
		if (!object.lightmap.IsValid())
			continue;
		if (!object.lightmap_render.IsValid())
			continue;

		if (object.IsLightmapRenderRequested())
		{
			max_width = std::max(max_width, object.lightmap.desc.width);
			max_height = std::max(max_height, object.lightmap.desc.height);
		}
	}

	static Texture lightmap_color_tmp;
	static Texture lightmap_depth_tmp;
	if (lightmap_color_tmp.desc.width < max_width || lightmap_color_tmp.desc.height < max_height)
	{
		TextureDesc desc;
		desc.width = wi::math::GetNextPowerOfTwo(max_width);
		desc.height = wi::math::GetNextPowerOfTwo(max_height);
		desc.format = Format::R16G16B16A16_FLOAT;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS | BindFlag::RENDER_TARGET; // Note: RENDER_TARGET is not used, but it's created with support for ResourceMiscFlag::ALIASING_TEXTURE_RT_DS
		desc.misc_flags = ResourceMiscFlag::ALIASING_TEXTURE_RT_DS;
		device->CreateTexture(&desc, nullptr, &lightmap_color_tmp);

		desc.format = Format::D16_UNORM;
		desc.bind_flags = BindFlag::DEPTH_STENCIL;
		desc.layout = ResourceState::DEPTHSTENCIL;
		desc.misc_flags = ResourceMiscFlag::NONE;
		device->CreateTexture(&desc, nullptr, &lightmap_depth_tmp, &lightmap_color_tmp); // aliased!
	}

	// Render lightmaps for each object:
	for (uint32_t requestIndex = 0; requestIndex < lightmap_request_count; ++requestIndex)
	{
		uint32_t objectIndex = *(scene.lightmap_requests.data() + requestIndex);
		const ObjectComponent& object = scene.objects[objectIndex];
		if (!object.lightmap.IsValid())
			continue;
		if (!object.lightmap_render.IsValid())
			continue;

		if (object.IsLightmapRenderRequested())
		{
			device->EventBegin("RenderObjectLightMap", cmd);

			const MeshComponent& mesh = scene.meshes[object.mesh_index];
			assert(!mesh.vertex_atlas.empty());
			assert(mesh.vb_atl.IsValid());

			const TextureDesc& desc = object.lightmap_render.GetDesc();

			device->Barrier(GPUBarrier::Aliasing(&lightmap_color_tmp, &lightmap_depth_tmp), cmd);

			// Note: depth is used to disallow overlapped pixel/primitive writes with conservative rasterization!
			if (object.lightmapIterationCount == 0)
			{
				RenderPassImage rp[] = {
					RenderPassImage::RenderTarget(&object.lightmap_render, RenderPassImage::LoadOp::CLEAR),
					RenderPassImage::DepthStencil(&lightmap_depth_tmp, RenderPassImage::LoadOp::CLEAR),
				};
				device->RenderPassBegin(rp, arraysize(rp), cmd);
			}
			else
			{
				RenderPassImage rp[] = {
					RenderPassImage::RenderTarget(&object.lightmap_render, RenderPassImage::LoadOp::LOAD),
					RenderPassImage::DepthStencil(&lightmap_depth_tmp, RenderPassImage::LoadOp::CLEAR),
				};
				device->RenderPassBegin(rp, arraysize(rp), cmd);
			}

			Viewport vp;
			vp.width = (float)desc.width;
			vp.height = (float)desc.height;
			device->BindViewports(1, &vp, cmd);

			device->BindPipelineState(&PSO_renderlightmap, cmd);

			device->BindIndexBuffer(&mesh.GetTopologyBuffer(), mesh.GetIndexFormat(), mesh.ib.offset, cmd); // GGMAX 3.159 (BR-0009 m1)

			LightmapPushConstants push;
			push.vb_pos_wind = mesh.vb_pos_wind.descriptor_srv;
			push.vb_nor = mesh.vb_nor.descriptor_srv;
			push.vb_atl = mesh.vb_atl.descriptor_srv;
			push.instanceIndex = objectIndex;
			device->PushConstants(&push, sizeof(push), cmd);

			RaytracingCB cb = {};
			cb.xTraceResolution.x = desc.width;
			cb.xTraceResolution.y = desc.height;
			cb.xTraceResolution_rcp.x = 1.0f / cb.xTraceResolution.x;
			cb.xTraceResolution_rcp.y = 1.0f / cb.xTraceResolution.y;
			cb.xTraceAccumulationFactor = 1.0f / (object.lightmapIterationCount + 1.0f); // accumulation factor (alpha)
			cb.xTraceUserData.x = raytraceBounceCount;
			XMFLOAT4 halton = wi::math::GetHaltonSequence(object.lightmapIterationCount); // for jittering the rasterization (good for eliminating atlas border artifacts)
			cb.xTracePixelOffset.x = (halton.x * 2 - 1) * cb.xTraceResolution_rcp.x;
			cb.xTracePixelOffset.y = (halton.y * 2 - 1) * cb.xTraceResolution_rcp.y;
			cb.xTracePixelOffset.x *= 1.4f;	// boost the jitter by a bit
			cb.xTracePixelOffset.y *= 1.4f;	// boost the jitter by a bit
			uint8_t instanceInclusionMask = 0xFF;
			cb.xTraceUserData.y = instanceInclusionMask;
			cb.xTraceSampleIndex = object.lightmapIterationCount;
			device->BindDynamicConstantBuffer(cb, CB_GETBINDSLOT(RaytracingCB), cmd);

			uint32_t indexStart = ~0u;
			uint32_t indexEnd = 0;

			uint32_t first_subset = 0;
			uint32_t last_subset = 0;
			mesh.GetLODSubsetRange(0, first_subset, last_subset);
			for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
			{
				const MeshComponent::MeshSubset& subset = mesh.subsets[subsetIndex];
				if (subset.indexCount == 0)
					continue;
				indexStart = std::min(indexStart, subset.indexOffset);
				indexEnd = std::max(indexEnd, subset.indexOffset + subset.indexCount);
			}

			if (indexEnd > indexStart)
			{
				const uint32_t indexCount = indexEnd - indexStart;
				device->DrawIndexed(indexCount, indexStart, 0, cmd);
				object.lightmapIterationCount++;
			}

			device->RenderPassEnd(cmd);

			device->Barrier(GPUBarrier::Aliasing(&lightmap_depth_tmp, &lightmap_color_tmp), cmd);

			// Expand opaque areas:
			{
				device->EventBegin("Lightmap expand", cmd);

				device->BindComputeShader(&shaders[CSTYPE_LIGHTMAP_EXPAND], cmd);

				// render -> lightmap
				{
					device->BindResource(&object.lightmap_render, 0, cmd);
					device->BindUAV(&object.lightmap, 0, cmd);

					device->Barrier(GPUBarrier::Image(&object.lightmap, object.lightmap.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

					device->Dispatch((desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE, (desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE, 1, cmd);

					device->Barrier(GPUBarrier::Image(&object.lightmap, ResourceState::UNORDERED_ACCESS, object.lightmap.desc.layout), cmd);
				}
				for (int repeat = 0; repeat < 2; ++repeat)
				{
					// lightmap -> temp
					{
						device->BindResource(&object.lightmap, 0, cmd);
						device->BindUAV(&lightmap_color_tmp, 0, cmd);

						device->Barrier(GPUBarrier::Image(&lightmap_color_tmp, lightmap_color_tmp.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

						device->Dispatch((desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE, (desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE, 1, cmd);

						device->Barrier(GPUBarrier::Image(&lightmap_color_tmp, ResourceState::UNORDERED_ACCESS, lightmap_color_tmp.desc.layout), cmd);
					}
					// temp -> lightmap
					{
						device->BindResource(&lightmap_color_tmp, 0, cmd);
						device->BindUAV(&object.lightmap, 0, cmd);

						device->Barrier(GPUBarrier::Image(&object.lightmap, object.lightmap.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

						device->Dispatch((desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE, (desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE, 1, cmd);

						device->Barrier(GPUBarrier::Image(&object.lightmap, ResourceState::UNORDERED_ACCESS, object.lightmap.desc.layout), cmd);
					}
				}
				device->EventEnd(cmd);
			}

			device->EventEnd(cmd);
		}
	}

	wi::profiler::EndRange(range);

}

bool gg_wetmap_cull_objects = true; // GGMAX 3.185
void RefreshWetmaps(const Visibility& vis, CommandList cmd)
{
	if (!vis.scene->IsWetmapProcessingRequired())
		return;
	if (!gg_wetmap_updates_enabled) // GGMAX 1.62e suspect kill-switch (SET_WETMAPS)
		return;

	device->EventBegin("RefreshWetmaps", cmd);
	auto gg_wetrange = wi::profiler::BeginRangeGPU("RefreshWetmaps", cmd); // GGMAX 3.159: it was invisible to the profiler (GPU idle)

	BindCommonResources(cmd);
	device->BindComputeShader(&shaders[CSTYPE_WETMAP_UPDATE], cmd);

	WetmapPush push = {};
	push.rain_amount = vis.scene->weather.rain_amount;
	// GGMAX 3.175: the time this frame, the turn counter, and whether the water level moved since the last pass
	const float gg_dt = vis.scene->dt * GetGameSpeed(); // = GetFrame().delta_time (UpdatePerFrameData)
	static uint32_t gg_wet_frame = 0;
	gg_wet_frame++;
	static float gg_last_level = 0; static bool gg_last_ocean = false;
	const bool gg_level_changed = gg_last_level != vis.scene->weather.oceanParameters.waterHeight || gg_last_ocean != vis.scene->weather.IsOceanEnabled();
	gg_last_level = vis.scene->weather.oceanParameters.waterHeight;
	gg_last_ocean = vis.scene->weather.IsOceanEnabled();

	// Note: every object wetmap is updated, not just visible
	for (uint32_t objectIndex = 0; objectIndex < vis.scene->objects.GetCount(); ++objectIndex)
	{
		const ObjectComponent& object = vis.scene->objects[objectIndex];
		if (!object.wetmap.IsValid())
			continue;

		uint32_t vertexCount = uint32_t(object.wetmap.desc.size / GetFormatStride(object.wetmap.desc.format));

		push.wetmap = device->GetDescriptorIndex(&object.wetmap, SubresourceType::UAV);

		if (push.wetmap < 0)
			continue;

		push.gg_delta_time = gg_dt;
		push.gg_force_dry = 0;
		// GGMAX 3.175: a new wetmap's first updates start from ZERO in the shader. The ClearUAV above does not always reach the
		// buffer (measured: 49 of 74 dry chunks on Z Island held left-over values up to 65535 = dark ground on dry hills).
		if (object.gg_wetmap_updates < 4)
			push.gg_force_dry = 2;

		// GGMAX 3.159 (BR-0009 FPS): terrain chunks whose wetness cannot change (see gg_terrain_wetmap_cull)
		// GGMAX 3.185: and every other object - the rule reads only the world box, which follows a moving object every frame
		if (((object.GetFilterMask() & FILTER_TERRAIN) || gg_wetmap_cull_objects) && objectIndex < vis.scene->aabb_objects.size())
		{
			const AABB& gg_box = vis.scene->aabb_objects[objectIndex];
			const bool gg_ocean = vis.scene->weather.IsOceanEnabled();
			const float gg_wh = vis.scene->weather.oceanParameters.waterHeight;
			// the bound is never below the ocean's own hard displacement bound (review: typed-in extreme Tile/Wave sizes
			// reach ~2400 units); deep counts only while the ocean really displaces (no displacement map = the shader dries)
			const float gg_bound = std::max(gg_terrain_wetmap_wave_bound, vis.scene->ocean.gg_height_bound);
			const bool gg_above = !gg_ocean || gg_box._min.y > gg_wh + gg_bound;
			const bool gg_deep = gg_ocean && vis.scene->ocean.IsValid() && gg_box._max.y < gg_wh - gg_bound - 0.12f * object.radius;
			const bool gg_rain = push.rain_amount > 0;
			if (gg_terrain_wetmap_cull != 0 && !gg_rain && object.gg_wetmap_updates >= 4)
			{
				if (gg_above && !object.gg_wetmap_latched)
				{
					gg_dbg_wetmap_skip_dry.fetch_add(1, std::memory_order_relaxed);
					continue;
				}
				if (gg_deep && object.gg_wetmap_deep_updates >= 4)
				{
					gg_dbg_wetmap_skip_deep.fetch_add(1, std::memory_order_relaxed);
					continue;
				}
			}

			// GGMAX 3.175: does it have to be updated THIS frame? (see gg_terrain_wetmap_interval)
			object.gg_wetmap_pending_dt = std::min(object.gg_wetmap_pending_dt + gg_dt, 1.0f);
			if (gg_terrain_wetmap_interval > 1 && !gg_rain && !gg_level_changed && object.gg_wetmap_updates >= 8)
			{
				const float gg_touch = vis.scene->ocean.gg_height_bound + 5.0f;
				const bool gg_shore = gg_ocean && gg_box._min.y < gg_wh + gg_touch && gg_box._max.y > gg_wh - gg_touch;
				const bool gg_now = gg_shore && vis.camera != nullptr && vis.camera->frustum.CheckBoxFast(gg_box);
				if (!gg_now && (gg_wet_frame + objectIndex) % (uint32_t)gg_terrain_wetmap_interval != 0)
				{
					gg_dbg_wetmap_waiting.fetch_add(1, std::memory_order_relaxed);
					continue;
				}
			}
			push.gg_delta_time = object.gg_wetmap_pending_dt;
			object.gg_wetmap_pending_dt = 0;

			// state is kept whether or not the cull is on, so switching it on mid-session is safe
			if (!gg_above || gg_rain)
				object.gg_wetmap_latched = true; // from here it may hold wetness, so it must keep updating to dry
			if (gg_deep)
			{
				if (object.gg_wetmap_deep_updates < 255)
					object.gg_wetmap_deep_updates++;
			}
			else
			{
				object.gg_wetmap_deep_updates = 0;
			}
		}
		if (object.gg_wetmap_updates < 255)
			object.gg_wetmap_updates++;

		push.instanceID = objectIndex;
		device->PushConstants(&push, sizeof(push), cmd);

		device->Dispatch((vertexCount + 63u) / 64u, 1, 1, cmd);
		gg_dbg_wetmap_dispatched.fetch_add(1, std::memory_order_relaxed);
		gg_dbg_wetmap_vertices.fetch_add(vertexCount, std::memory_order_relaxed);
	}

	// Note: only visible hair particles will be updated, becasue invisible ones will not have valid vertices
	for (uint32_t hairIndex : vis.visibleHairs)
	{
		const wi::HairParticleSystem& hair = vis.scene->hairs[hairIndex];
		if (!hair.wetmap.IsValid())
			continue;

		uint32_t vertexCount = uint32_t(hair.wetmap.size / sizeof(uint16_t));

		push.wetmap = hair.wetmap.descriptor_uav;

		if (push.wetmap < 0)
			continue;

		// GGMAX 1.50: GG grass (grass_type != 0) is force-dried instead of wetted — culled strands'
		// zero positions read as underwater and would ratchet to wet~0.8 (dark on reveal). See knob.
		push.gg_force_dry = (!gg_grass_wetmap && hair.grass_type != 0) ? 1u : 0u;
		push.gg_delta_time = gg_dt; // GGMAX 3.175
		if (push.gg_force_dry != 0)
		{
			// GGMAX 3.175: once dry it stays dry - nothing else writes this buffer (reset in CreateRenderData)
			if (gg_grass_wetmap_dry_once != 0 && hair.gg_wetmap_dry_updates >= 4)
			{
				gg_dbg_wetmap_hair_skipped.fetch_add(1, std::memory_order_relaxed);
				continue;
			}
			if (hair.gg_wetmap_dry_updates < 255)
				hair.gg_wetmap_dry_updates++;
		}
		else
		{
			hair.gg_wetmap_dry_updates = 0;
		}
		gg_dbg_wetmap_hair_dispatched.fetch_add(1, std::memory_order_relaxed);
		gg_dbg_wetmap_hair_vertices.fetch_add(vertexCount, std::memory_order_relaxed);
		push.instanceID = uint32_t(vis.scene->objects.GetCount() + hairIndex);
		device->PushConstants(&push, sizeof(push), cmd);

		device->Dispatch((vertexCount + 63u) / 64u, 1, 1, cmd);
	}

	wi::profiler::EndRange(gg_wetrange); // GGMAX 3.159
	device->EventEnd(cmd);
}

// GGMAX 3.121: see GG_SetFrameCBOverride (wiRenderer.h). One slot per thread: a command list is
// recorded on one thread, and the override is only ever live for one list at a time on it.
struct GGFrameCBOverride
{
	void* cmd = nullptr;	// CommandList::internal_state of the list it belongs to; nullptr = none
	GPUBuffer buffer;
	uint64_t offset = 0;
};
static thread_local GGFrameCBOverride gg_framecb_override;
void GG_SetFrameCBOverride(CommandList cmd, const GPUBuffer& buffer, uint64_t offset)
{
	gg_framecb_override.cmd = cmd.internal_state;
	gg_framecb_override.buffer = buffer;
	gg_framecb_override.offset = offset;
	device->BindConstantBuffer(&gg_framecb_override.buffer, CBSLOT_RENDERER_FRAME, cmd, offset);
}
void GG_ClearFrameCBOverride(CommandList cmd)
{
	if (gg_framecb_override.cmd != cmd.internal_state) return;
	gg_framecb_override.cmd = nullptr;
	gg_framecb_override.buffer = {};	// drop the reference: the buffer is per-frame upload memory
	gg_framecb_override.offset = 0;
}
bool GG_HasFrameCBOverride(CommandList cmd)
{
	return gg_framecb_override.cmd != nullptr && gg_framecb_override.cmd == cmd.internal_state;
}
void BindCommonResources(CommandList cmd)
{
	if (GG_HasFrameCBOverride(cmd))
	{
		device->BindConstantBuffer(&gg_framecb_override.buffer, CBSLOT_RENDERER_FRAME, cmd, gg_framecb_override.offset);
	}
	else
	{
		device->BindConstantBuffer(&buffers[BUFFERTYPE_FRAMECB], CBSLOT_RENDERER_FRAME, cmd);
	}
}

void BindCameraCB(
	const CameraComponent& camera,
	const CameraComponent& camera_previous,
	const CameraComponent& camera_reflection,
	CommandList cmd
)
{
	CameraCB cb;
	cb.init();
	ShaderCamera& shadercam = cb.cameras[0];

	shadercam.options = camera.shadercamera_options;
	if (camera.IsOrtho())
	{
		shadercam.options |= SHADERCAMERA_OPTION_ORTHO;
	}

	XMMATRIX invVP = camera.GetInvViewProjection();

	XMStoreFloat4x4(&shadercam.view_projection, camera.GetViewProjection());
	XMStoreFloat4x4(&shadercam.view, camera.GetView());
	XMStoreFloat4x4(&shadercam.projection, camera.GetProjection());
	shadercam.position = camera.Eye;
	shadercam.distance_from_origin = XMVectorGetX(XMVector3Length(XMLoadFloat3(&shadercam.position)));
	XMStoreFloat4x4(&shadercam.inverse_view, camera.GetInvView());
	XMStoreFloat4x4(&shadercam.inverse_projection, camera.GetInvProjection());
	XMStoreFloat4x4(&shadercam.inverse_view_projection, invVP);
	shadercam.forward = camera.At;
	shadercam.up = camera.Up;
	shadercam.z_near = camera.zNearP;
	shadercam.z_far = camera.zFarP;
	shadercam.z_near_rcp = 1.0f / std::max(0.0001f, shadercam.z_near);
	shadercam.z_far_rcp = 1.0f / std::max(0.0001f, shadercam.z_far);
	shadercam.z_range = abs(shadercam.z_far - shadercam.z_near);
	shadercam.z_range_rcp = 1.0f / std::max(0.0001f, shadercam.z_range);
	shadercam.clip_plane = camera.clipPlane;
	shadercam.reflection_plane = camera_reflection.clipPlaneOriginal;

	static_assert(arraysize(camera.frustum.planes) == arraysize(shadercam.frustum.planes), "Mismatch!");
	for (int i = 0; i < arraysize(camera.frustum.planes); ++i)
	{
		shadercam.frustum.planes[i] = camera.frustum.planes[i];
	}

	XMStoreFloat4(&shadercam.frustum_corners.cornersNEAR[0], XMVector3TransformCoord(XMVectorSet(-1, 1, 1, 1), invVP));
	XMStoreFloat4(&shadercam.frustum_corners.cornersNEAR[1], XMVector3TransformCoord(XMVectorSet(1, 1, 1, 1), invVP));
	XMStoreFloat4(&shadercam.frustum_corners.cornersNEAR[2], XMVector3TransformCoord(XMVectorSet(-1, -1, 1, 1), invVP));
	XMStoreFloat4(&shadercam.frustum_corners.cornersNEAR[3], XMVector3TransformCoord(XMVectorSet(1, -1, 1, 1), invVP));

	XMStoreFloat4(&shadercam.frustum_corners.cornersFAR[0], XMVector3TransformCoord(XMVectorSet(-1, 1, 0, 1), invVP));
	XMStoreFloat4(&shadercam.frustum_corners.cornersFAR[1], XMVector3TransformCoord(XMVectorSet(1, 1, 0, 1), invVP));
	XMStoreFloat4(&shadercam.frustum_corners.cornersFAR[2], XMVector3TransformCoord(XMVectorSet(-1, -1, 0, 1), invVP));
	XMStoreFloat4(&shadercam.frustum_corners.cornersFAR[3], XMVector3TransformCoord(XMVectorSet(1, -1, 0, 1), invVP));

	shadercam.temporalaa_jitter = camera.jitter;
	shadercam.temporalaa_jitter_prev = camera_previous.jitter;

	XMStoreFloat4x4(&shadercam.previous_view, camera_previous.GetView());
	XMStoreFloat4x4(&shadercam.previous_projection, camera_previous.GetProjection());
	XMStoreFloat4x4(&shadercam.previous_view_projection, camera_previous.GetViewProjection());
	XMStoreFloat4x4(&shadercam.previous_inverse_view_projection, camera_previous.GetInvViewProjection());
	XMStoreFloat4x4(&shadercam.reflection_view_projection, camera_reflection.GetViewProjection());
	XMStoreFloat4x4(&shadercam.reflection_inverse_view_projection, camera_reflection.GetInvViewProjection());
	XMStoreFloat4x4(&shadercam.reprojection, camera.GetInvViewProjection() * camera_previous.GetViewProjection());

	shadercam.focal_length = camera.focal_length;
	shadercam.aperture_size = camera.aperture_size;
	shadercam.aperture_shape = camera.aperture_shape;

	shadercam.canvas_size = float2(camera.canvas.GetLogicalWidth(), camera.canvas.GetLogicalHeight());
	shadercam.canvas_size_rcp = float2(1.0f / shadercam.canvas_size.x, 1.0f / shadercam.canvas_size.y);
	shadercam.internal_resolution = uint2((uint)camera.width, (uint)camera.height);
	shadercam.internal_resolution_rcp = float2(1.0f / std::max(1u, shadercam.internal_resolution.x), 1.0f / std::max(1u, shadercam.internal_resolution.y));

	shadercam.scissor.x = camera.scissor.left;
	shadercam.scissor.y = camera.scissor.top;
	shadercam.scissor.z = camera.scissor.right;
	shadercam.scissor.w = camera.scissor.bottom;

	// scissor_uv is also offset by 0.5 (half pixel) to avoid going over last pixel center with bilinear sampler:
	shadercam.scissor_uv.x = (shadercam.scissor.x + 0.5f) * shadercam.internal_resolution_rcp.x;
	shadercam.scissor_uv.y = (shadercam.scissor.y + 0.5f) * shadercam.internal_resolution_rcp.y;
	shadercam.scissor_uv.z = (shadercam.scissor.z - 0.5f) * shadercam.internal_resolution_rcp.x;
	shadercam.scissor_uv.w = (shadercam.scissor.w - 0.5f) * shadercam.internal_resolution_rcp.y;

	shadercam.entity_culling_tilecount = GetEntityCullingTileCount(shadercam.internal_resolution);
	shadercam.entity_culling_tile_bucket_count_flat = shadercam.entity_culling_tilecount.x * shadercam.entity_culling_tilecount.y * SHADER_ENTITY_TILE_BUCKET_COUNT;
	shadercam.sample_count = camera.sample_count;
	shadercam.visibility_tilecount = GetVisibilityTileCount(shadercam.internal_resolution);
	shadercam.visibility_tilecount_flat = shadercam.visibility_tilecount.x * shadercam.visibility_tilecount.y;

	shadercam.texture_primitiveID_index = camera.texture_primitiveID_index;
	shadercam.texture_depth_index = camera.texture_depth_index;
	shadercam.texture_lineardepth_index = camera.texture_lineardepth_index;
	shadercam.texture_velocity_index = camera.texture_velocity_index;
	shadercam.texture_normal_index = camera.texture_normal_index;
	shadercam.texture_roughness_index = camera.texture_roughness_index;
	shadercam.buffer_entitytiles_index = camera.buffer_entitytiles_index;
	shadercam.texture_reflection_index = camera.texture_reflection_index;
	shadercam.texture_reflection_depth_index = camera.texture_reflection_depth_index;
	shadercam.texture_refraction_index = camera.texture_refraction_index;
	shadercam.texture_waterriples_index = camera.texture_waterriples_index;
	shadercam.texture_ao_index = camera.texture_ao_index;
	shadercam.texture_ssr_index = camera.texture_ssr_index;
	shadercam.texture_ssgi_index = camera.texture_ssgi_index;
	shadercam.texture_rtshadow_index = camera.texture_rtshadow_index;
	shadercam.texture_rtdiffuse_index = camera.texture_rtdiffuse_index;
	shadercam.texture_surfelgi_index = camera.texture_surfelgi_index;
	shadercam.texture_depth_index_prev = camera_previous.texture_depth_index;
	shadercam.texture_vxgi_diffuse_index = camera.texture_vxgi_diffuse_index;
	shadercam.texture_vxgi_specular_index = camera.texture_vxgi_specular_index;
	shadercam.texture_reprojected_depth_index = camera.texture_reprojected_depth_index;

	device->BindDynamicConstantBuffer(cb, CBSLOT_RENDERER_CAMERA, cmd);
}

void CreateLuminanceResources(LuminanceResources& res, XMUINT2 resolution)
{
	float values[LUMINANCE_NUM_HISTOGRAM_BINS + 1 + 1] = {}; // 1 exposure + 1 luminance value + histogram
	GPUBufferDesc desc;
	desc.size = sizeof(values);
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.misc_flags = ResourceMiscFlag::BUFFER_RAW;
	device->CreateBuffer(&desc, values, &res.luminance);
	device->SetName(&res.luminance, "luminance");
}
void ComputeLuminance(
	const LuminanceResources& res,
	const Texture& sourceImage,
	CommandList cmd,
	float adaption_rate,
	float eyeadaptionkey
)
{
	device->EventBegin("Compute Luminance", cmd);
	auto range = wi::profiler::BeginRangeGPU("Luminance", cmd);

	PostProcess postprocess;
	postprocess.resolution.x = sourceImage.desc.width / 2;
	postprocess.resolution.y = sourceImage.desc.height / 2;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	luminance_adaptionrate = adaption_rate;
	luminance_log_min = -10.0f;
	luminance_log_max = 2.0f;
	luminance_log_range = luminance_log_max - luminance_log_min;
	luminance_log_range_rcp = 1.0f / luminance_log_range;
	luminance_pixelcount = float(postprocess.resolution.x * postprocess.resolution.y);
	luminance_eyeadaptionkey = eyeadaptionkey;

	device->BindUAV(&res.luminance, 0, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Buffer(&res.luminance, ResourceState::SHADER_RESOURCE, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Pass 1 : Compute log luminance and reduction
	{
		device->BindComputeShader(&shaders[CSTYPE_LUMINANCE_PASS1], cmd);
		device->BindResource(&sourceImage, 0, cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->Dispatch(
			(postprocess.resolution.x + LUMINANCE_BLOCKSIZE - 1) / LUMINANCE_BLOCKSIZE,
			(postprocess.resolution.y + LUMINANCE_BLOCKSIZE - 1) / LUMINANCE_BLOCKSIZE,
			1,
			cmd
		);

		device->Barrier(GPUBarrier::Memory(), cmd);
	}

	// Pass 2 : Reduce into 1x1 texture
	{
		device->BindComputeShader(&shaders[CSTYPE_LUMINANCE_PASS2], cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->Dispatch(1, 1, 1, cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Buffer(&res.luminance, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

void CreateBloomResources(BloomResources& res, XMUINT2 resolution)
{
	TextureDesc desc;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.format = Format::R11G11B10_FLOAT;
	desc.width = resolution.x / 4;
	desc.height = resolution.y / 4;
	desc.mip_levels = std::min(5u, (uint32_t)std::log2(std::max(desc.width, desc.height)));
	device->CreateTexture(&desc, nullptr, &res.texture_bloom);
	device->SetName(&res.texture_bloom, "bloom.texture_bloom");
	device->CreateTexture(&desc, nullptr, &res.texture_temp);
	device->SetName(&res.texture_temp, "bloom.texture_temp");

	for (uint32_t i = 0; i < res.texture_bloom.desc.mip_levels; ++i)
	{
		int subresource_index;
		subresource_index = device->CreateSubresource(&res.texture_bloom, SubresourceType::SRV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_temp, SubresourceType::SRV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_bloom, SubresourceType::UAV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_temp, SubresourceType::UAV, 0, 1, i, 1);
		assert(subresource_index == i);
	}
}
void ComputeBloom(
	const BloomResources& res,
	const Texture& input,
	CommandList cmd,
	float threshold,
	float exposure,
	const GPUBuffer* buffer_luminance
)
{
	device->EventBegin("Bloom", cmd);
	auto range = wi::profiler::BeginRangeGPU("Bloom", cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_bloom, res.texture_bloom.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temp, res.texture_temp.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&res.texture_bloom, 0, cmd);
	device->ClearUAV(&res.texture_temp, 0, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(&res.texture_bloom),
			GPUBarrier::Memory(&res.texture_temp),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Separate bright parts of image to bloom texture:
	{
		device->EventBegin("Bloom Separate", cmd);

		const TextureDesc& desc = res.texture_bloom.GetDesc();

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_BLOOMSEPARATE], cmd);

		Bloom bloom;
		bloom.resolution_rcp.x = 1.0f / desc.width;
		bloom.resolution_rcp.y = 1.0f / desc.height;
		bloom.threshold = threshold;
		bloom.exposure = exposure;
		bloom.texture_input = device->GetDescriptorIndex(&input, SubresourceType::SRV);
		bloom.texture_output = device->GetDescriptorIndex(&res.texture_bloom, SubresourceType::UAV);
		bloom.buffer_input_luminance = device->GetDescriptorIndex(buffer_luminance, SubresourceType::SRV);
		device->PushConstants(&bloom, sizeof(bloom), cmd);

		device->Dispatch(
			(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_bloom, ResourceState::UNORDERED_ACCESS, res.texture_bloom.desc.layout),
			GPUBarrier::Image(&res.texture_temp, ResourceState::UNORDERED_ACCESS, res.texture_temp.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventBegin("Bloom Mipchain", cmd);
	MIPGEN_OPTIONS mipopt;
	mipopt.gaussian_temp = &res.texture_temp;
	mipopt.wide_gauss = true;
	GenerateMipChain(res.texture_bloom, MIPGENFILTER_GAUSSIAN, cmd, mipopt);
	device->EventEnd(cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

void ComputeShadingRateClassification(
	const Texture& output,
	const Texture& debugUAV,
	CommandList cmd
)
{
	device->EventBegin("ComputeShadingRateClassification", cmd);
	auto range = wi::profiler::BeginRangeGPU("ComputeShadingRateClassification", cmd);

	if (GetVariableRateShadingClassificationDebug())
	{
		device->BindUAV(&debugUAV, 1, cmd);

		device->BindComputeShader(&shaders[CSTYPE_SHADINGRATECLASSIFICATION_DEBUG], cmd);
	}
	else
	{
		device->BindComputeShader(&shaders[CSTYPE_SHADINGRATECLASSIFICATION], cmd);
	}

	const TextureDesc& desc = output.GetDesc();

	ShadingRateClassification shadingrate = {}; // zero init the shading rates!
	shadingrate.TileSize = device->GetVariableRateShadingTileSize();
	device->WriteShadingRateValue(ShadingRate::RATE_1X1, &shadingrate.SHADING_RATE_1X1);
	device->WriteShadingRateValue(ShadingRate::RATE_1X2, &shadingrate.SHADING_RATE_1X2);
	device->WriteShadingRateValue(ShadingRate::RATE_2X1, &shadingrate.SHADING_RATE_2X1);
	device->WriteShadingRateValue(ShadingRate::RATE_2X2, &shadingrate.SHADING_RATE_2X2);
	device->WriteShadingRateValue(ShadingRate::RATE_2X4, &shadingrate.SHADING_RATE_2X4);
	device->WriteShadingRateValue(ShadingRate::RATE_4X2, &shadingrate.SHADING_RATE_4X2);
	device->WriteShadingRateValue(ShadingRate::RATE_4X4, &shadingrate.SHADING_RATE_4X4);
	device->PushConstants(&shadingrate, sizeof(shadingrate), cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	// Whole threadgroup for each tile:
	device->Dispatch(desc.width, desc.height, 1, cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

void CreateVisibilityResources(VisibilityResources& res, XMUINT2 resolution, bool include_payload)
{
	res.tile_count = GetVisibilityTileCount(resolution);
	{
		GPUBufferDesc desc;
		desc.stride = sizeof(ShaderTypeBin);
		desc.size = desc.stride * (MaterialComponent::SHADERTYPE_COUNT + 1); // +1 for sky
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED | ResourceMiscFlag::INDIRECT_ARGS;
		bool success = device->CreateBuffer(&desc, nullptr, &res.bins);
		assert(success);
		device->SetName(&res.bins, "res.bins");

		desc.stride = sizeof(VisibilityTile);
		desc.size = desc.stride * res.tile_count.x * res.tile_count.y * (MaterialComponent::SHADERTYPE_COUNT + 1); // +1 for sky
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
		success = device->CreateBuffer(&desc, nullptr, &res.binned_tiles);
		assert(success);
		device->SetName(&res.binned_tiles, "res.binned_tiles");
	}
	{
		TextureDesc desc;
		desc.width = resolution.x;
		desc.height = resolution.y;
		desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
		desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;

		desc.format = Format::R16G16_FLOAT;
		device->CreateTexture(&desc, nullptr, &res.texture_normals);
		device->SetName(&res.texture_normals, "res.texture_normals");

		desc.format = Format::R8_UNORM;
		device->CreateTexture(&desc, nullptr, &res.texture_roughness);
		device->SetName(&res.texture_roughness, "res.texture_roughness");

		if (include_payload)
		{
			desc.format = Format::R32G32B32A32_UINT;
			device->CreateTexture(&desc, nullptr, &res.texture_payload_0);
			device->SetName(&res.texture_payload_0, "res.texture_payload_0");
			device->CreateTexture(&desc, nullptr, &res.texture_payload_1);
			device->SetName(&res.texture_payload_1, "res.texture_payload_1");
		}
		else
		{
			res.texture_payload_0 = {};
			res.texture_payload_1 = {};
		}
	}
}
// GGMAX 3.179: writes the screen bounds of the visible water to output (4 uints, see the shader). Needs the main camera CB bound.
void GG_ReflectionBounds(const GPUBuffer& output, XMUINT2 resolution, float water_height, float wave_height, CommandList cmd)
{
	if (!shaders[CSTYPE_GG_REFLECTIONBOUNDS].IsValid()) return;
	device->EventBegin("GG_ReflectionBounds", cmd);
	auto range = wi::profiler::BeginRangeGPU("Reflection Bounds", cmd);
	device->Barrier(GPUBarrier::Buffer(&output, ResourceState::COPY_SRC, ResourceState::UNORDERED_ACCESS), cmd);
	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);
	device->BindComputeShader(&shaders[CSTYPE_GG_REFLECTIONBOUNDS], cmd);
	GGReflectionBounds push = {};
	push.resolution = resolution;
	push.water_height = water_height;
	push.wave_height = wave_height;
	push.output = device->GetDescriptorIndex(&output, SubresourceType::UAV);
	device->PushConstants(&push, sizeof(push), cmd);
	device->Dispatch((resolution.x / 2 + 8) / 8, (resolution.y / 2 + 8) / 8, 1, cmd);
	device->Barrier(GPUBarrier::Buffer(&output, ResourceState::UNORDERED_ACCESS, ResourceState::COPY_SRC), cmd);
	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

void Visibility_Prepare(
	const VisibilityResources& res,
	const Texture& input_primitiveID, // can be MSAA
	const Texture& input_customDepth, // GGMAX 3.77: depth for ID-less draws
	CommandList cmd,
	const Texture* gg_input_depth // GGMAX 3.185: the drawn depth buffer; the two above are not read then
)
{
	device->EventBegin("Visibility_Prepare", cmd);
	auto range = wi::profiler::BeginRangeGPU("Visibility_Prepare", cmd);

	BindCommonResources(cmd);

	// Note: the tile_count here must be valid whether the VisibilityResources was created or not!
	XMUINT2 tile_count = GetVisibilityTileCount(XMUINT2(input_primitiveID.desc.width, input_primitiveID.desc.height));

	// Beginning barriers, clears:
	if(res.IsValid())
	{
		ShaderTypeBin bins[SHADERTYPE_BIN_COUNT + 1];
		for (uint i = 0; i < arraysize(bins); ++i)
		{
			ShaderTypeBin& bin = bins[i];
			bin.dispatchX = 0; // will be used for atomic add in shader
			bin.dispatchY = 1;
			bin.dispatchZ = 1;
			bin.shaderType = i;
		}
		device->UpdateBuffer(&res.bins, bins, cmd);
		PushBarrier(GPUBarrier::Buffer(&res.bins, ResourceState::COPY_DST, ResourceState::UNORDERED_ACCESS));
		PushBarrier(GPUBarrier::Buffer(&res.binned_tiles, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
		FlushBarriers(cmd);
	}

	// Resolve:
	//	PrimitiveID -> depth, lineardepth
	//	Binning classification
	{
		device->EventBegin("Resolve", cmd);
		const bool msaa = input_primitiveID.GetDesc().sample_count > 1;

		device->BindResource(gg_input_depth ? gg_input_depth : &input_primitiveID, 0, cmd);
		// GGMAX 3.77: prepass RT1. A zero PrimitiveID means "nothing wrote an ID here", which
		// is NOT the same as sky - the GG customDraw passes write real depth and no ID.
		device->BindResource(&input_customDepth, 1, cmd);

		GPUResource unbind;

		if (res.IsValid())
		{
			device->BindUAV(&res.bins, 0, cmd);
			device->BindUAV(&res.binned_tiles, 1, cmd);
		}
		else
		{
			device->BindUAV(&unbind, 0, cmd);
			device->BindUAV(&unbind, 1, cmd);
		}

		if (res.depthbuffer)
		{
			device->BindUAV(res.depthbuffer, 3, cmd, 0);
			device->BindUAV(res.depthbuffer, 4, cmd, 1);
			device->BindUAV(res.depthbuffer, 5, cmd, 2);
			device->BindUAV(res.depthbuffer, 6, cmd, 3);
			device->BindUAV(res.depthbuffer, 7, cmd, 4);
			PushBarrier(GPUBarrier::Image(res.depthbuffer, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
		}
		else
		{
			device->BindUAV(&unbind, 3, cmd);
			device->BindUAV(&unbind, 4, cmd);
			device->BindUAV(&unbind, 5, cmd);
			device->BindUAV(&unbind, 6, cmd);
			device->BindUAV(&unbind, 7, cmd);
		}
		if (res.lineardepth)
		{
			device->BindUAV(res.lineardepth, 8, cmd, 0);
			device->BindUAV(res.lineardepth, 9, cmd, 1);
			device->BindUAV(res.lineardepth, 10, cmd, 2);
			device->BindUAV(res.lineardepth, 11, cmd, 3);
			device->BindUAV(res.lineardepth, 12, cmd, 4);
			PushBarrier(GPUBarrier::Image(res.lineardepth, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
		}
		else
		{
			device->BindUAV(&unbind, 8, cmd);
			device->BindUAV(&unbind, 9, cmd);
			device->BindUAV(&unbind, 10, cmd);
			device->BindUAV(&unbind, 11, cmd);
			device->BindUAV(&unbind, 12, cmd);
		}
		if (res.primitiveID_resolved)
		{
			device->BindUAV(res.primitiveID_resolved, 13, cmd);
			PushBarrier(GPUBarrier::Image(res.primitiveID_resolved, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
		}
		else
		{
			device->BindUAV(&unbind, 13, cmd);
		}
		FlushBarriers(cmd);

		if (res.depthbuffer && !gg_input_depth) // GGMAX 3.185: every texel is written below
		{
			device->ClearUAV(res.depthbuffer, 0, cmd);
		}
		if (res.lineardepth && !gg_input_depth)
		{
			device->ClearUAV(res.lineardepth, 0, cmd);
		}
		if (res.primitiveID_resolved)
		{
			device->ClearUAV(res.primitiveID_resolved, 0, cmd);
		}
		device->Barrier(GPUBarrier::Memory(), cmd);

		device->BindComputeShader(&shaders[gg_input_depth ? CSTYPE_GG_DEPTHRESOLVE : (msaa ? CSTYPE_VISIBILITY_RESOLVE_MSAA : CSTYPE_VISIBILITY_RESOLVE)], cmd);

		device->Dispatch(
			tile_count.x,
			tile_count.y,
			1,
			cmd
		);

		if (res.depthbuffer)
		{
			PushBarrier(GPUBarrier::Image(res.depthbuffer, ResourceState::UNORDERED_ACCESS, res.depthbuffer->desc.layout));
		}
		if (res.lineardepth)
		{
			PushBarrier(GPUBarrier::Image(res.lineardepth, ResourceState::UNORDERED_ACCESS, res.lineardepth->desc.layout));
		}
		if (res.primitiveID_resolved)
		{
			PushBarrier(GPUBarrier::Image(res.primitiveID_resolved, ResourceState::UNORDERED_ACCESS, res.primitiveID_resolved->desc.layout));
		}
		if (res.IsValid())
		{
			PushBarrier(GPUBarrier::Buffer(&res.bins, ResourceState::UNORDERED_ACCESS, ResourceState::INDIRECT_ARGUMENT));
			PushBarrier(GPUBarrier::Buffer(&res.binned_tiles, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE));
		}
		FlushBarriers(cmd);

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Visibility_Surface(
	const VisibilityResources& res,
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("Visibility_Surface", cmd);
	auto range = wi::profiler::BeginRangeGPU("Visibility_Surface", cmd);

	BindCommonResources(cmd);

	// First, do a bunch of resource discards to initialize texture metadata:
	PushBarrier(GPUBarrier::Image(&output, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&res.texture_normals, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&res.texture_roughness, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&res.texture_payload_0, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&res.texture_payload_1, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS));
	FlushBarriers(cmd);

	device->ClearUAV(&res.texture_normals, 0, cmd);
	device->ClearUAV(&res.texture_roughness, 0, cmd);
	device->ClearUAV(&res.texture_payload_0, 0, cmd);
	device->ClearUAV(&res.texture_payload_1, 0, cmd);
	device->Barrier(GPUBarrier::Memory(), cmd);

	device->BindResource(&res.binned_tiles, 0, cmd);
	device->BindUAV(&output, 0, cmd);
	device->BindUAV(&res.texture_normals, 1, cmd);
	device->BindUAV(&res.texture_roughness, 2, cmd);
	device->BindUAV(&res.texture_payload_0, 3, cmd);
	device->BindUAV(&res.texture_payload_1, 4, cmd);

	const uint visibility_tilecount_flat = res.tile_count.x * res.tile_count.y;
	uint visibility_tile_offset = 0;

	// surface dispatches per material type:
	device->EventBegin("Surface parameters", cmd);
	for (uint i = 0; i < MaterialComponent::SHADERTYPE_COUNT; ++i)
	{
		device->BindComputeShader(&shaders[CSTYPE_VISIBILITY_SURFACE_PERMUTATION_BEGIN + i], cmd);
		device->PushConstants(&visibility_tile_offset, sizeof(visibility_tile_offset), cmd);
		device->DispatchIndirect(&res.bins, i * sizeof(ShaderTypeBin) + offsetof(ShaderTypeBin, dispatchX), cmd);
		visibility_tile_offset += visibility_tilecount_flat;
	}
	device->EventEnd(cmd);

	// sky dispatch:
	device->EventBegin("Sky", cmd);
	device->BindComputeShader(&shaders[CSTYPE_VISIBILITY_SKY], cmd);
	device->PushConstants(&visibility_tile_offset, sizeof(visibility_tile_offset), cmd);
	device->DispatchIndirect(&res.bins, MaterialComponent::SHADERTYPE_COUNT * sizeof(ShaderTypeBin) + offsetof(ShaderTypeBin, dispatchX), cmd);
	device->EventEnd(cmd);

	// Ending barriers:
	//	These resources will be used by other post processing effects
	PushBarrier(GPUBarrier::Image(&res.texture_normals, ResourceState::UNORDERED_ACCESS, res.texture_normals.desc.layout));
	PushBarrier(GPUBarrier::Image(&res.texture_roughness, ResourceState::UNORDERED_ACCESS, res.texture_roughness.desc.layout));
	FlushBarriers(cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Visibility_Surface_Reduced(
	const VisibilityResources& res,
	CommandList cmd
)
{
	device->EventBegin("Visibility_Surface_Reduced", cmd);
	auto range = wi::profiler::BeginRangeGPU("Visibility_Surface_Reduced", cmd);

	BindCommonResources(cmd);

	PushBarrier(GPUBarrier::Image(&res.texture_normals, res.texture_normals.desc.layout, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&res.texture_roughness, res.texture_roughness.desc.layout, ResourceState::UNORDERED_ACCESS));
	FlushBarriers(cmd);

	device->ClearUAV(&res.texture_normals, 0, cmd);
	device->ClearUAV(&res.texture_roughness, 0, cmd);
	device->Barrier(GPUBarrier::Memory(), cmd);

	device->BindResource(&res.binned_tiles, 0, cmd);
	device->BindUAV(&res.texture_normals, 1, cmd);
	device->BindUAV(&res.texture_roughness, 2, cmd);

	const uint visibility_tilecount_flat = res.tile_count.x * res.tile_count.y;
	uint visibility_tile_offset = 0;

	// surface dispatches per material type:
	device->EventBegin("Surface parameters", cmd);
	for (uint i = 0; i < MaterialComponent::SHADERTYPE_COUNT; ++i)
	{
		if (i != MaterialComponent::SHADERTYPE_UNLIT) // this won't need surface parameter write out
		{
			device->BindComputeShader(&shaders[CSTYPE_VISIBILITY_SURFACE_REDUCED_PERMUTATION_BEGIN + i], cmd);
			device->PushConstants(&visibility_tile_offset, sizeof(visibility_tile_offset), cmd);
			device->DispatchIndirect(&res.bins, i * sizeof(ShaderTypeBin) + offsetof(ShaderTypeBin, dispatchX), cmd);
		}
		visibility_tile_offset += visibility_tilecount_flat;
	}
	device->EventEnd(cmd);

	// Ending barriers:
	//	These resources will be used by other post processing effects
	PushBarrier(GPUBarrier::Image(&res.texture_normals, ResourceState::UNORDERED_ACCESS, res.texture_normals.desc.layout));
	PushBarrier(GPUBarrier::Image(&res.texture_roughness, ResourceState::UNORDERED_ACCESS, res.texture_roughness.desc.layout));
	FlushBarriers(cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Visibility_Shade(
	const VisibilityResources& res,
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("Visibility_Shade", cmd);
	auto range = wi::profiler::BeginRangeGPU("Visibility_Shade", cmd);

	BindCommonResources(cmd);

	PushBarrier(GPUBarrier::Image(&res.texture_payload_0, ResourceState::UNORDERED_ACCESS, res.texture_payload_0.desc.layout));
	PushBarrier(GPUBarrier::Image(&res.texture_payload_1, ResourceState::UNORDERED_ACCESS, res.texture_payload_1.desc.layout));
	FlushBarriers(cmd);

	device->BindResource(&res.binned_tiles, 0, cmd);
	device->BindResource(&res.texture_payload_0, 2, cmd);
	device->BindResource(&res.texture_payload_1, 3, cmd);
	device->BindUAV(&output, 0, cmd);

	const uint visibility_tilecount_flat = res.tile_count.x * res.tile_count.y;
	uint visibility_tile_offset = 0;

	// shading dispatches per material type:
	for (uint i = 0; i < MaterialComponent::SHADERTYPE_COUNT; ++i)
	{
		if (i != MaterialComponent::SHADERTYPE_UNLIT && i != MaterialComponent::SHADERTYPE_INTERIORMAPPING) // these shaders are special, already written out their final color in the surface shader
		{
			device->BindComputeShader(&shaders[CSTYPE_VISIBILITY_SHADE_PERMUTATION_BEGIN + i], cmd);
			device->PushConstants(&visibility_tile_offset, sizeof(visibility_tile_offset), cmd);
			device->DispatchIndirect(&res.bins, i * sizeof(ShaderTypeBin) + offsetof(ShaderTypeBin, dispatchX), cmd);
		}
		visibility_tile_offset += visibility_tilecount_flat;
	}

	PushBarrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout));
	FlushBarriers(cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Visibility_Velocity(
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("Visibility_Velocity", cmd);
	auto range = wi::profiler::BeginRangeGPU("Visibility_Velocity", cmd);

	BindCommonResources(cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->BindComputeShader(&shaders[CSTYPE_VISIBILITY_VELOCITY], cmd);
	device->BindUAV(&output, 0, cmd);
	device->Dispatch(
		(output.desc.width + 7u) / 8u,
		(output.desc.height + 7u) / 8u,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

void CreateSurfelGIResources(SurfelGIResources& res, XMUINT2 resolution)
{
	TextureDesc desc;
	desc.format = Format::R11G11B10_FLOAT;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	device->CreateTexture(&desc, nullptr, &res.result_halfres);
	device->SetName(&res.result_halfres, "surfelGI.result_halfres");
	desc.width = resolution.x;
	desc.height = resolution.y;
	device->CreateTexture(&desc, nullptr, &res.result);
	device->SetName(&res.result, "surfelGI.result");
}
void SurfelGI_Coverage(
	const SurfelGIResources& res,
	const Scene& scene,
	const Texture& lineardepth,
	const Texture& debugUAV,
	CommandList cmd
)
{
	device->EventBegin("SurfelGI - Coverage", cmd);
	auto prof_range = wi::profiler::BeginRangeGPU("SurfelGI - Coverage", cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Buffer(&scene.surfelgi.statsBuffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.result_halfres, res.result_halfres.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.result, res.result.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}
	device->ClearUAV(&res.result_halfres, 0, cmd);
	device->ClearUAV(&res.result, 0, cmd);
	device->Barrier(GPUBarrier::Memory(), cmd);


	// Coverage:
	{
		device->EventBegin("Coverage", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SURFEL_COVERAGE], cmd);

		SurfelDebugPushConstants push;
		push.debug = GetSurfelGIDebugEnabled();
		device->PushConstants(&push, sizeof(push), cmd);

		device->BindResource(&scene.surfelgi.surfelBuffer, 0, cmd);
		device->BindResource(&scene.surfelgi.gridBuffer, 1, cmd);
		device->BindResource(&scene.surfelgi.cellBuffer, 2, cmd);
		device->BindResource(&scene.surfelgi.momentsTexture, 3, cmd);

		const GPUResource* uavs[] = {
			&scene.surfelgi.dataBuffer,
			&scene.surfelgi.deadBuffer,
			&scene.surfelgi.aliveBuffer[1],
			&scene.surfelgi.statsBuffer,
			&res.result_halfres,
			&debugUAV
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.result_halfres.desc.width + 15) / 16,
			(res.result_halfres.desc.height + 15) / 16,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.result_halfres, ResourceState::UNORDERED_ACCESS, res.result_halfres.desc.layout),
				GPUBarrier::Image(&res.result, ResourceState::UNORDERED_ACCESS, res.result.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// surfel count -> indirect args (for next frame):
	{
		device->EventBegin("Indirect args", cmd);
		const GPUResource* uavs[] = {
			&scene.surfelgi.statsBuffer,
			&scene.surfelgi.indirectBuffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->BindComputeShader(&shaders[CSTYPE_SURFEL_INDIRECTPREPARE], cmd);
		device->Dispatch(1, 1, 1, cmd);

		device->EventEnd(cmd);
	}

	Postprocess_Upsample_Bilateral(
		res.result_halfres,
		lineardepth,
		res.result,
		cmd,
		false,
		2
	);

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}
void SurfelGI(
	const SurfelGIResources& res,
	const Scene& scene,
	CommandList cmd
)
{
	if (!scene.TLAS.IsValid() && !scene.BVH.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	auto prof_range = wi::profiler::BeginRangeGPU("SurfelGI", cmd);
	device->EventBegin("SurfelGI", cmd);

	BindCommonResources(cmd);

	if (!scene.surfelgi.cleared)
	{
		scene.surfelgi.cleared = true;
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&scene.surfelgi.momentsTexture, scene.surfelgi.momentsTexture.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
		device->ClearUAV(&scene.surfelgi.momentsTexture, 0, cmd);
		device->ClearUAV(&scene.surfelgi.varianceBuffer, 0, cmd);
		for (auto& x : barriers)
		{
			std::swap(x.image.layout_before, x.image.layout_after);
		}
		device->Barrier(barriers, arraysize(barriers), cmd);
		device->Barrier(GPUBarrier::Memory(), cmd);
	}

	// Grid reset:
	{
		device->EventBegin("Grid Reset", cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.gridBuffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->ClearUAV(&scene.surfelgi.gridBuffer, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&scene.surfelgi.gridBuffer), cmd);

		device->EventEnd(cmd);
	}

	// Update:
	{
		device->EventBegin("Update", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SURFEL_UPDATE], cmd);

		device->BindResource(&scene.surfelgi.aliveBuffer[0], 1, cmd);

		const GPUResource* uavs[] = {
			&scene.surfelgi.surfelBuffer,
			&scene.surfelgi.gridBuffer,
			&scene.surfelgi.aliveBuffer[1],
			&scene.surfelgi.deadBuffer,
			&scene.surfelgi.statsBuffer,
			&scene.surfelgi.rayBuffer,
			&scene.surfelgi.dataBuffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->DispatchIndirect(&scene.surfelgi.indirectBuffer, SURFEL_INDIRECT_OFFSET_ITERATE, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.surfelBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
				GPUBarrier::Buffer(&scene.surfelgi.dataBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Grid offsets:
	{
		device->EventBegin("Grid Offsets", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SURFEL_GRIDOFFSETS], cmd);

		const GPUResource* uavs[] = {
			&scene.surfelgi.gridBuffer,
			&scene.surfelgi.cellBuffer,
			&scene.surfelgi.statsBuffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.cellBuffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(SURFEL_TABLE_SIZE + 63) / 64,
			1,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.statsBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Binning:
	{
		device->EventBegin("Binning", cmd);
		device->BindComputeShader(&shaders[CSTYPE_SURFEL_BINNING], cmd);

		device->BindResource(&scene.surfelgi.surfelBuffer, 0, cmd);
		device->BindResource(&scene.surfelgi.aliveBuffer[0], 1, cmd);
		device->BindResource(&scene.surfelgi.statsBuffer, 2, cmd);

		const GPUResource* uavs[] = {
			&scene.surfelgi.gridBuffer,
			&scene.surfelgi.cellBuffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->DispatchIndirect(&scene.surfelgi.indirectBuffer, SURFEL_INDIRECT_OFFSET_ITERATE, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.gridBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
				GPUBarrier::Buffer(&scene.surfelgi.cellBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Raytracing:
	{
		device->EventBegin("Raytrace", cmd);

		device->BindComputeShader(&shaders[CSTYPE_SURFEL_RAYTRACE], cmd);

		PushConstantsSurfelRaytrace push;
		uint8_t instanceInclusionMask = 0xFF;
		push.instanceInclusionMask = instanceInclusionMask;
		device->PushConstants(&push, sizeof(push), cmd);

		device->BindResource(&scene.surfelgi.surfelBuffer, 0, cmd);
		device->BindResource(&scene.surfelgi.statsBuffer, 1, cmd);
		device->BindResource(&scene.surfelgi.gridBuffer, 2, cmd);
		device->BindResource(&scene.surfelgi.cellBuffer, 3, cmd);
		device->BindResource(&scene.surfelgi.aliveBuffer[0], 4, cmd);
		device->BindResource(&scene.surfelgi.momentsTexture, 5, cmd);

		const GPUResource* uavs[] = {
			&scene.surfelgi.rayBuffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->DispatchIndirect(&scene.surfelgi.indirectBuffer, SURFEL_INDIRECT_OFFSET_RAYTRACE, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.rayBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Integrate rays:
	{
		device->EventBegin("Integrate", cmd);

		device->BindComputeShader(&shaders[CSTYPE_SURFEL_INTEGRATE], cmd);

		device->BindResource(&scene.surfelgi.statsBuffer, 0, cmd);
		device->BindResource(&scene.surfelgi.gridBuffer, 1, cmd);
		device->BindResource(&scene.surfelgi.cellBuffer, 2, cmd);
		device->BindResource(&scene.surfelgi.aliveBuffer[0], 3, cmd);
		device->BindResource(&scene.surfelgi.rayBuffer, 4, cmd);

		const GPUResource* uavs[] = {
			&scene.surfelgi.dataBuffer,
			&scene.surfelgi.varianceBuffer,
			&scene.surfelgi.momentsTexture,
			&scene.surfelgi.surfelBuffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.dataBuffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Buffer(&scene.surfelgi.surfelBuffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&scene.surfelgi.momentsTexture, scene.surfelgi.momentsTexture.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->DispatchIndirect(&scene.surfelgi.indirectBuffer, SURFEL_INDIRECT_OFFSET_INTEGRATE, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&scene.surfelgi.dataBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
				GPUBarrier::Buffer(&scene.surfelgi.surfelBuffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
				GPUBarrier::Image(&scene.surfelgi.momentsTexture, ResourceState::UNORDERED_ACCESS, scene.surfelgi.momentsTexture.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}

void DDGI(
	const wi::scene::Scene& scene,
	CommandList cmd
)
{
	if (!scene.TLAS.IsValid() && !scene.BVH.IsValid())
		return;

	if (GetDDGIRayCount() == 0)
		return;

	if (!scene.ddgi.ray_buffer.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	auto prof_range = wi::profiler::BeginRangeGPU("DDGI", cmd);
	device->EventBegin("DDGI", cmd);

	if (scene.ddgi.frame_index == 0)
	{
		device->Barrier(GPUBarrier::Image(&scene.ddgi.depth_texture, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS), cmd);
		device->Barrier(GPUBarrier::Buffer(&scene.ddgi.probe_buffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS), cmd);
		device->Barrier(GPUBarrier::Buffer(&scene.ddgi.variance_buffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS), cmd);
		device->ClearUAV(&scene.ddgi.probe_buffer, 0, cmd);
		device->ClearUAV(&scene.ddgi.depth_texture, 0, cmd);
		device->ClearUAV(&scene.ddgi.variance_buffer, 0, cmd);
		device->ClearUAV(&scene.ddgi.rayallocation_buffer, 0, cmd);
		device->ClearUAV(&scene.ddgi.raycount_buffer, 0, cmd);
		device->ClearUAV(&scene.ddgi.ray_buffer, 0, cmd);
		device->Barrier(GPUBarrier::Memory(), cmd);
		device->Barrier(GPUBarrier::Image(&scene.ddgi.depth_texture, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE), cmd);
		device->Barrier(GPUBarrier::Buffer(&scene.ddgi.probe_buffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE), cmd);
		device->Barrier(GPUBarrier::Buffer(&scene.ddgi.variance_buffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE), cmd);
	}

	BindCommonResources(cmd);

	DDGIPushConstants push;
	uint8_t instanceInclusionMask = 0xFF;
	push.instanceInclusionMask = instanceInclusionMask;
	push.frameIndex = scene.ddgi.frame_index;
	push.rayCount = std::min(GetDDGIRayCount(), DDGI_MAX_RAYCOUNT);
	push.blendSpeed = GetDDGIBlendSpeed();

	// Ray allocation:
	{
		device->EventBegin("Ray allocation", cmd);

		device->BindComputeShader(&shaders[CSTYPE_DDGI_RAYALLOCATION], cmd);
		device->PushConstants(&push, sizeof(push), cmd);

		const GPUResource* res[] = {
			&scene.ddgi.variance_buffer,
		};
		device->BindResources(res, 0, arraysize(res), cmd);

		const GPUResource* uavs[] = {
			&scene.ddgi.rayallocation_buffer,
			&scene.ddgi.raycount_buffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->ClearUAV(&scene.ddgi.rayallocation_buffer, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&scene.ddgi.rayallocation_buffer), cmd);

		device->Dispatch(scene.shaderscene.ddgi.probe_count, 1, 1, cmd);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(&scene.ddgi.rayallocation_buffer),
			GPUBarrier::Buffer(&scene.ddgi.raycount_buffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Indirect prepare:
	{
		device->EventBegin("Indirect prepare", cmd);

		device->BindComputeShader(&shaders[CSTYPE_DDGI_INDIRECTPREPARE], cmd);

		const GPUResource* uavs[] = {
			&scene.ddgi.rayallocation_buffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(1, 1, 1, cmd);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Buffer(&scene.ddgi.rayallocation_buffer, ResourceState::UNORDERED_ACCESS, ResourceState::INDIRECT_ARGUMENT | ResourceState::SHADER_RESOURCE_COMPUTE),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Raytracing:
	{
		device->EventBegin("Raytrace", cmd);

		device->BindComputeShader(&shaders[CSTYPE_DDGI_RAYTRACE], cmd);
		device->PushConstants(&push, sizeof(push), cmd);

		MiscCB cb = {};
		float angle = wi::random::GetRandom(0.0f, 1.0f) * XM_2PI;
		XMVECTOR axis = XMVectorSet(
			wi::random::GetRandom(-1.0f, 1.0f),
			wi::random::GetRandom(-1.0f, 1.0f),
			wi::random::GetRandom(-1.0f, 1.0f),
			0
		);
		axis = XMVector3Normalize(axis);
		XMStoreFloat4x4(&cb.g_xTransform, XMMatrixRotationAxis(axis, angle));
		device->BindDynamicConstantBuffer(cb, CB_GETBINDSLOT(MiscCB), cmd);

		const GPUResource* res[] = {
			&scene.ddgi.rayallocation_buffer,
			&scene.ddgi.raycount_buffer,
		};
		device->BindResources(res, 0, arraysize(res), cmd);

		const GPUResource* uavs[] = {
			&scene.ddgi.ray_buffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->DispatchIndirect(&scene.ddgi.rayallocation_buffer, 0, cmd);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Buffer(&scene.ddgi.ray_buffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
			GPUBarrier::Image(&scene.ddgi.depth_texture, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&scene.ddgi.variance_buffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&scene.ddgi.raycount_buffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
			GPUBarrier::Buffer(&scene.ddgi.probe_buffer, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Update:
	{
		device->EventBegin("Update", cmd);

		device->BindComputeShader(&shaders[CSTYPE_DDGI_UPDATE], cmd);
		device->PushConstants(&push, sizeof(push), cmd);

		const GPUResource* res[] = {
			&scene.ddgi.ray_buffer,
			&scene.ddgi.raycount_buffer,
		};
		device->BindResources(res, 0, arraysize(res), cmd);

		const GPUResource* uavs[] = {
			&scene.ddgi.variance_buffer,
			&scene.ddgi.probe_buffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(scene.shaderscene.ddgi.probe_count, 1, 1, cmd);

		device->EventEnd(cmd);
	}

	// Update Depth:
	{
		device->EventBegin("Update Depth", cmd);

		device->BindComputeShader(&shaders[CSTYPE_DDGI_UPDATE_DEPTH], cmd);
		device->PushConstants(&push, sizeof(push), cmd);

		const GPUResource* res[] = {
			&scene.ddgi.ray_buffer,
			&scene.ddgi.raycount_buffer,
		};
		device->BindResources(res, 0, arraysize(res), cmd);

		const GPUResource* uavs[] = {
			&scene.ddgi.depth_texture,
			&scene.ddgi.probe_buffer,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(scene.shaderscene.ddgi.probe_count, 1, 1, cmd);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Buffer(&scene.ddgi.probe_buffer, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
			GPUBarrier::Image(&scene.ddgi.depth_texture, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}

void Postprocess_Blur_Gaussian(
	const Texture& input,
	const Texture& temp,
	const Texture& output,
	CommandList cmd,
	int mip_src,
	int mip_dst,
	bool wide
)
{
	device->EventBegin("Postprocess_Blur_Gaussian", cmd);

	SHADERTYPE cs = CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_FLOAT4;
	switch (output.GetDesc().format)
	{
	case Format::R16_UNORM:
	case Format::R8_UNORM:
	case Format::R16_FLOAT:
	case Format::R32_FLOAT:
		cs = wide ? CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_WIDE_FLOAT1 : CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_FLOAT1;
		break;
	case Format::R11G11B10_FLOAT:
	case Format::R16G16B16A16_UNORM:
	case Format::R8G8B8A8_UNORM:
	case Format::B8G8R8A8_UNORM:
	case Format::R10G10B10A2_UNORM:
	case Format::R16G16B16A16_FLOAT:
	case Format::R32G32B32A32_FLOAT:
		cs = wide ? CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_WIDE_FLOAT4 : CSTYPE_POSTPROCESS_BLUR_GAUSSIAN_FLOAT4;
		break;
	default:
		assert(0); // implement format!
		break;
	}
	device->BindComputeShader(&shaders[cs], cmd);

	PushBarrier(GPUBarrier::Image(&temp, temp.desc.layout, ResourceState::UNORDERED_ACCESS, mip_dst));
	FlushBarriers(cmd);

	if (mip_dst < 0)
	{
		if (!gg_skip_output_clears) // GGMAX 3.185
			device->ClearUAV(&temp, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&temp), cmd);
	}

	// Horizontal:
	{
		const TextureDesc& desc = temp.GetDesc();

		PostProcess postprocess;
		postprocess.resolution.x = desc.width;
		postprocess.resolution.y = desc.height;
		if (mip_dst > 0)
		{
			postprocess.resolution.x >>= mip_dst;
			postprocess.resolution.y >>= mip_dst;
		}
		postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
		postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
		postprocess.params0.x = 1;
		postprocess.params0.y = 0;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&input, 0, cmd, mip_src);
		device->BindUAV(&temp, 0, cmd, mip_dst);

		device->Dispatch(
			(postprocess.resolution.x + POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT - 1) / POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT,
			postprocess.resolution.y,
			1,
			cmd
		);

	}

	PushBarrier(GPUBarrier::Image(&temp, ResourceState::UNORDERED_ACCESS, temp.desc.layout, mip_dst));
	PushBarrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS, mip_dst));
	FlushBarriers(cmd);

	if (mip_dst < 0)
	{
		if (!gg_skip_output_clears) // GGMAX 3.185
			device->ClearUAV(&output, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&output), cmd);
	}

	// Vertical:
	{
		const TextureDesc& desc = output.GetDesc();

		PostProcess postprocess;
		postprocess.resolution.x = desc.width;
		postprocess.resolution.y = desc.height;
		if (mip_dst > 0)
		{
			postprocess.resolution.x >>= mip_dst;
			postprocess.resolution.y >>= mip_dst;
		}
		postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
		postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
		postprocess.params0.x = 0;
		postprocess.params0.y = 1;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&temp, 0, cmd, mip_dst); // <- also mip_dst because it's second pass!
		device->BindUAV(&output, 0, cmd, mip_dst);

		device->Dispatch(
			postprocess.resolution.x,
			(postprocess.resolution.y + POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT - 1) / POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT,
			1,
			cmd
		);

		device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout, mip_dst), cmd);

	}

	device->EventEnd(cmd);
}
void Postprocess_Blur_Bilateral(
	const Texture& input,
	const Texture& lineardepth,
	const Texture& temp,
	const Texture& output,
	CommandList cmd,
	float depth_threshold,
	int mip_src,
	int mip_dst,
	bool wide
)
{
	device->EventBegin("Postprocess_Blur_Bilateral", cmd);

	SHADERTYPE cs = CSTYPE_POSTPROCESS_BLUR_BILATERAL_FLOAT4;
	switch (output.GetDesc().format)
	{
	case Format::R16_UNORM:
	case Format::R8_UNORM:
	case Format::R16_FLOAT:
	case Format::R32_FLOAT:
		cs = wide ? CSTYPE_POSTPROCESS_BLUR_BILATERAL_WIDE_FLOAT1 : CSTYPE_POSTPROCESS_BLUR_BILATERAL_FLOAT1;
		break;
	case Format::R11G11B10_FLOAT:
	case Format::R16G16B16A16_UNORM:
	case Format::R8G8B8A8_UNORM:
	case Format::B8G8R8A8_UNORM:
	case Format::R10G10B10A2_UNORM:
	case Format::R16G16B16A16_FLOAT:
	case Format::R32G32B32A32_FLOAT:
		cs = wide ? CSTYPE_POSTPROCESS_BLUR_BILATERAL_WIDE_FLOAT4 : CSTYPE_POSTPROCESS_BLUR_BILATERAL_FLOAT4;
		break;
	default:
		assert(0); // implement format!
		break;
	}
	device->BindComputeShader(&shaders[cs], cmd);

	PushBarrier(GPUBarrier::Image(&temp, temp.desc.layout, ResourceState::UNORDERED_ACCESS, mip_dst));
	FlushBarriers(cmd);

	if (mip_dst < 0)
	{
		device->ClearUAV(&temp, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&temp), cmd);
	}

	// Horizontal:
	{
		const TextureDesc& desc = temp.GetDesc();

		PostProcess postprocess;
		postprocess.resolution.x = desc.width;
		postprocess.resolution.y = desc.height;
		if (mip_dst > 0)
		{
			postprocess.resolution.x >>= mip_dst;
			postprocess.resolution.y >>= mip_dst;
		}
		postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
		postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
		postprocess.params0.x = 1;
		postprocess.params0.y = 0;
		postprocess.params0.w = depth_threshold;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&input, 0, cmd, mip_src);
		device->BindUAV(&temp, 0, cmd, mip_dst);

		device->Dispatch(
			(postprocess.resolution.x + POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT - 1) / POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT,
			postprocess.resolution.y,
			1,
			cmd
		);

	}

	PushBarrier(GPUBarrier::Image(&temp, ResourceState::UNORDERED_ACCESS, temp.desc.layout, mip_dst));
	PushBarrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS, mip_dst));
	FlushBarriers(cmd);

	if (mip_dst < 0)
	{
		device->ClearUAV(&output, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&output), cmd);
	}

	// Vertical:
	{
		const TextureDesc& desc = output.GetDesc();

		PostProcess postprocess;
		postprocess.resolution.x = desc.width;
		postprocess.resolution.y = desc.height;
		if (mip_dst > 0)
		{
			postprocess.resolution.x >>= mip_dst;
			postprocess.resolution.y >>= mip_dst;
		}
		postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
		postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
		postprocess.params0.x = 0;
		postprocess.params0.y = 1;
		postprocess.params0.w = depth_threshold;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&temp, 0, cmd, mip_dst); // <- also mip_dst because it's second pass!
		device->BindUAV(&output, 0, cmd, mip_dst);

		device->Dispatch(
			postprocess.resolution.x,
			(postprocess.resolution.y + POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT - 1) / POSTPROCESS_BLUR_GAUSSIAN_THREADCOUNT,
			1,
			cmd
		);

		device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout, mip_dst), cmd);

	}

	device->EventEnd(cmd);
}
void CreateSSAOResources(SSAOResources& res, XMUINT2 resolution)
{
	TextureDesc desc;
	desc.format = Format::R8_UNORM;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	device->CreateTexture(&desc, nullptr, &res.temp);
}
void Postprocess_SSAO(
	const SSAOResources& res,
	const Texture& lineardepth,
	const Texture& output,
	CommandList cmd,
	float range,
	uint32_t samplecount,
	float power
)
{
	device->EventBegin("Postprocess_SSAO", cmd);
	auto prof_range = wi::profiler::BeginRangeGPU("SSAO", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSAO], cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	ssao_range = range;
	ssao_samplecount = (float)samplecount;
	ssao_power = power;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.temp, res.temp.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&output, 0, cmd);
	device->ClearUAV(&res.temp, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			GPUBarrier::Image(&res.temp, ResourceState::UNORDERED_ACCESS, res.temp.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}


	Postprocess_Blur_Bilateral(output, lineardepth, res.temp, output, cmd, 1.2f, -1, -1, true);

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}
void Postprocess_HBAO(
	const SSAOResources& res,
	const CameraComponent& camera,
	const Texture& lineardepth,
	const Texture& output,
	CommandList cmd,
	float power
)
{
	device->EventBegin("Postprocess_HBAO", cmd);
	auto prof_range = wi::profiler::BeginRangeGPU("HBAO", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_HBAO], cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = 1;
	postprocess.params0.y = 0;
	hbao_power = power;

	// Load first element of projection matrix which is the cotangent of the horizontal FOV divided by 2.
	const float TanHalfFovH = 1.0f / camera.Projection.m[0][0];
	const float FocalLenX = 1.0f / TanHalfFovH * ((float)postprocess.resolution.y / (float)postprocess.resolution.x);
	const float FocalLenY = 1.0f / TanHalfFovH;
	const float InvFocalLenX = 1.0f / FocalLenX;
	const float InvFocalLenY = 1.0f / FocalLenY;
	const float UVToViewAX = 2.0f * InvFocalLenX;
	const float UVToViewAY = -2.0f * InvFocalLenY;
	const float UVToViewBX = -1.0f * InvFocalLenX;
	const float UVToViewBY = 1.0f * InvFocalLenY;
	postprocess.params1.x = UVToViewAX;
	postprocess.params1.y = UVToViewAY;
	postprocess.params1.z = UVToViewBX;
	postprocess.params1.w = UVToViewBY;

	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	// horizontal pass:
	{
		device->BindResource(wi::texturehelper::getWhite(), 0, cmd);
		const GPUResource* uavs[] = {
			&res.temp,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.temp, res.temp.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->ClearUAV(&output, 0, cmd);
		device->ClearUAV(&res.temp, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&res.temp), cmd);

		device->Dispatch(
			(postprocess.resolution.x + POSTPROCESS_HBAO_THREADCOUNT - 1) / POSTPROCESS_HBAO_THREADCOUNT,
			postprocess.resolution.y,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(&output),
				GPUBarrier::Image(&res.temp, ResourceState::UNORDERED_ACCESS, res.temp.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

	}

	// vertical pass:
	{
		postprocess.params0.x = 0;
		postprocess.params0.y = 1;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.temp, 0, cmd);
		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			postprocess.resolution.x,
			(postprocess.resolution.y + POSTPROCESS_HBAO_THREADCOUNT - 1) / POSTPROCESS_HBAO_THREADCOUNT,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

	}

	//Postprocess_Blur_Bilateral(output, lineardepth, res.temp, output, cmd, 1.2f, -1, -1, true);

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}
void CreateMSAOResources(MSAOResources& res, XMUINT2 resolution)
{
	res.cleared = false;

	TextureDesc saved_desc;
	saved_desc.format = Format::R32_FLOAT;
	saved_desc.width = resolution.x;
	saved_desc.height = resolution.y;
	saved_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	saved_desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;

	const uint32_t bufferWidth = saved_desc.width;
	const uint32_t bufferWidth1 = (bufferWidth + 1) / 2;
	const uint32_t bufferWidth2 = (bufferWidth + 3) / 4;
	const uint32_t bufferWidth3 = (bufferWidth + 7) / 8;
	const uint32_t bufferWidth4 = (bufferWidth + 15) / 16;
	const uint32_t bufferWidth5 = (bufferWidth + 31) / 32;
	const uint32_t bufferWidth6 = (bufferWidth + 63) / 64;
	const uint32_t bufferHeight = saved_desc.height;
	const uint32_t bufferHeight1 = (bufferHeight + 1) / 2;
	const uint32_t bufferHeight2 = (bufferHeight + 3) / 4;
	const uint32_t bufferHeight3 = (bufferHeight + 7) / 8;
	const uint32_t bufferHeight4 = (bufferHeight + 15) / 16;
	const uint32_t bufferHeight5 = (bufferHeight + 31) / 32;
	const uint32_t bufferHeight6 = (bufferHeight + 63) / 64;

	TextureDesc desc = saved_desc;
	desc.width = bufferWidth1;
	desc.height = bufferHeight1;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_downsize1);
	desc.width = bufferWidth3;
	desc.height = bufferHeight3;
	desc.array_size = 16;
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_tiled1);

	desc = saved_desc;
	desc.width = bufferWidth2;
	desc.height = bufferHeight2;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_downsize2);
	desc.width = bufferWidth4;
	desc.height = bufferHeight4;
	desc.array_size = 16;
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_tiled2);

	desc = saved_desc;
	desc.width = bufferWidth3;
	desc.height = bufferHeight3;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_downsize3);
	desc.width = bufferWidth5;
	desc.height = bufferHeight5;
	desc.array_size = 16;
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_tiled3);

	desc = saved_desc;
	desc.width = bufferWidth4;
	desc.height = bufferHeight4;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_downsize4);
	desc.width = bufferWidth6;
	desc.height = bufferHeight6;
	desc.array_size = 16;
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_lineardepth_tiled4);

	desc = saved_desc;
	desc.format = Format::R8_UNORM;
	desc.width = bufferWidth1;
	desc.height = bufferHeight1;
	device->CreateTexture(&desc, nullptr, &res.texture_ao_merged1);
	device->CreateTexture(&desc, nullptr, &res.texture_ao_hq1);
	device->CreateTexture(&desc, nullptr, &res.texture_ao_smooth1);
	desc.width = bufferWidth2;
	desc.height = bufferHeight2;
	device->CreateTexture(&desc, nullptr, &res.texture_ao_merged2);
	device->CreateTexture(&desc, nullptr, &res.texture_ao_hq2);
	device->CreateTexture(&desc, nullptr, &res.texture_ao_smooth2);
	desc.width = bufferWidth3;
	desc.height = bufferHeight3;
	device->CreateTexture(&desc, nullptr, &res.texture_ao_merged3);
	device->CreateTexture(&desc, nullptr, &res.texture_ao_hq3);
	device->CreateTexture(&desc, nullptr, &res.texture_ao_smooth3);
	desc.width = bufferWidth4;
	desc.height = bufferHeight4;
	device->CreateTexture(&desc, nullptr, &res.texture_ao_merged4);
	device->CreateTexture(&desc, nullptr, &res.texture_ao_hq4);
}
void Postprocess_MSAO(
	const MSAOResources& res,
	const CameraComponent& camera,
	const Texture& lineardepth,
	const Texture& output,
	CommandList cmd,
	float power
	)
{
	device->EventBegin("Postprocess_MSAO", cmd);
	auto prof_range = wi::profiler::BeginRangeGPU("MSAO", cmd);

	// Pre-clear:
	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_downsize1, res.texture_lineardepth_downsize1.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_tiled1, res.texture_lineardepth_tiled1.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_downsize2, res.texture_lineardepth_downsize2.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_tiled2, res.texture_lineardepth_tiled2.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_downsize3, res.texture_lineardepth_downsize3.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_tiled3, res.texture_lineardepth_tiled3.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_downsize4, res.texture_lineardepth_downsize4.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_lineardepth_tiled4, res.texture_lineardepth_tiled4.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_merged1, res.texture_ao_merged1.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_hq1, res.texture_ao_hq1.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_smooth1, res.texture_ao_smooth1.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_merged2, res.texture_ao_merged2.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_hq2, res.texture_ao_hq2.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_smooth2, res.texture_ao_smooth2.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_merged3, res.texture_ao_merged3.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_hq3, res.texture_ao_hq3.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_smooth3, res.texture_ao_smooth3.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_merged4, res.texture_ao_merged4.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_ao_hq4, res.texture_ao_hq4.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
		device->ClearUAV(&output, 0, cmd); // always clear this
		if (!res.cleared) // clear the rest only at first time
		{
			res.cleared = true;
			device->ClearUAV(&res.texture_lineardepth_downsize1, 0, cmd);
			device->ClearUAV(&res.texture_lineardepth_tiled1, 0, cmd);
			device->ClearUAV(&res.texture_lineardepth_downsize2, 0, cmd);
			device->ClearUAV(&res.texture_lineardepth_tiled2, 0, cmd);
			device->ClearUAV(&res.texture_lineardepth_downsize3, 0, cmd);
			device->ClearUAV(&res.texture_lineardepth_tiled3, 0, cmd);
			device->ClearUAV(&res.texture_lineardepth_downsize4, 0, cmd);
			device->ClearUAV(&res.texture_lineardepth_tiled4, 0, cmd);
			device->ClearUAV(&res.texture_ao_merged1, 0, cmd);
			device->ClearUAV(&res.texture_ao_hq1, 0, cmd);
			device->ClearUAV(&res.texture_ao_smooth1, 0, cmd);
			device->ClearUAV(&res.texture_ao_merged2, 0, cmd);
			device->ClearUAV(&res.texture_ao_hq2, 0, cmd);
			device->ClearUAV(&res.texture_ao_smooth2, 0, cmd);
			device->ClearUAV(&res.texture_ao_merged3, 0, cmd);
			device->ClearUAV(&res.texture_ao_hq3, 0, cmd);
			device->ClearUAV(&res.texture_ao_smooth3, 0, cmd);
			device->ClearUAV(&res.texture_ao_merged4, 0, cmd);
			device->ClearUAV(&res.texture_ao_hq4, 0, cmd);
		}
		for (auto& x : barriers)
		{
			std::swap(x.image.layout_before, x.image.layout_after);
		}
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Depth downsampling + deinterleaving pass1:
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO_PREPAREDEPTHBUFFERS1], cmd);
		MSAO_PREPARE gg_prepare = {};
		gg_prepare.gg_mode = gg_msao_downsample_mode;
		gg_prepare.gg_edge = gg_msao_downsample_edge;
		device->PushConstants(&gg_prepare, sizeof(gg_prepare), cmd);

		const GPUResource* uavs[] = {
			&res.texture_lineardepth_downsize1,
			&res.texture_lineardepth_tiled1,
			&res.texture_lineardepth_downsize2,
			&res.texture_lineardepth_tiled2,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_lineardepth_downsize1, res.texture_lineardepth_downsize1.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_lineardepth_tiled1, res.texture_lineardepth_tiled1.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_lineardepth_downsize2, res.texture_lineardepth_downsize2.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_lineardepth_tiled2, res.texture_lineardepth_tiled2.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		const TextureDesc& desc = res.texture_lineardepth_tiled2.GetDesc();
		device->Dispatch(desc.width, desc.height, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_lineardepth_downsize1, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_downsize1.desc.layout),
				GPUBarrier::Image(&res.texture_lineardepth_tiled1, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_tiled1.desc.layout),
				GPUBarrier::Image(&res.texture_lineardepth_downsize2, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_downsize2.desc.layout),
				GPUBarrier::Image(&res.texture_lineardepth_tiled2, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_tiled2.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

	}

	// Depth downsampling + deinterleaving pass2:
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO_PREPAREDEPTHBUFFERS2], cmd);
		MSAO_PREPARE gg_prepare = {};
		gg_prepare.gg_mode = gg_msao_downsample_mode;
		gg_prepare.gg_edge = gg_msao_downsample_edge;
		device->PushConstants(&gg_prepare, sizeof(gg_prepare), cmd);

		device->BindResource(&res.texture_lineardepth_downsize2, 0, cmd);

		const GPUResource* uavs[] = {
			&res.texture_lineardepth_downsize3,
			&res.texture_lineardepth_tiled3,
			&res.texture_lineardepth_downsize4,
			&res.texture_lineardepth_tiled4,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_lineardepth_downsize3, res.texture_lineardepth_downsize3.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_lineardepth_tiled3, res.texture_lineardepth_tiled3.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_lineardepth_downsize4, res.texture_lineardepth_downsize4.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_lineardepth_tiled4, res.texture_lineardepth_tiled4.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		const TextureDesc& desc = res.texture_lineardepth_tiled4.GetDesc();
		device->Dispatch(desc.width, desc.height, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_lineardepth_downsize3, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_downsize3.desc.layout),
				GPUBarrier::Image(&res.texture_lineardepth_tiled3, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_tiled3.desc.layout),
				GPUBarrier::Image(&res.texture_lineardepth_downsize4, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_downsize4.desc.layout),
				GPUBarrier::Image(&res.texture_lineardepth_tiled4, ResourceState::UNORDERED_ACCESS, res.texture_lineardepth_tiled4.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

	}


	float SampleThickness[12];
	SampleThickness[0] = sqrt(1.0f - 0.2f * 0.2f);
	SampleThickness[1] = sqrt(1.0f - 0.4f * 0.4f);
	SampleThickness[2] = sqrt(1.0f - 0.6f * 0.6f);
	SampleThickness[3] = sqrt(1.0f - 0.8f * 0.8f);
	SampleThickness[4] = sqrt(1.0f - 0.2f * 0.2f - 0.2f * 0.2f);
	SampleThickness[5] = sqrt(1.0f - 0.2f * 0.2f - 0.4f * 0.4f);
	SampleThickness[6] = sqrt(1.0f - 0.2f * 0.2f - 0.6f * 0.6f);
	SampleThickness[7] = sqrt(1.0f - 0.2f * 0.2f - 0.8f * 0.8f);
	SampleThickness[8] = sqrt(1.0f - 0.4f * 0.4f - 0.4f * 0.4f);
	SampleThickness[9] = sqrt(1.0f - 0.4f * 0.4f - 0.6f * 0.6f);
	SampleThickness[10] = sqrt(1.0f - 0.4f * 0.4f - 0.8f * 0.8f);
	SampleThickness[11] = sqrt(1.0f - 0.6f * 0.6f - 0.6f * 0.6f);
	const float RejectionFalloff = 2.0f * power;
	const float Accentuation = 0.1f;

	// The msao_compute will be called repeatedly, so create a local lambda for it:
	auto msao_compute = [&](const Texture& write_result, const Texture& read_depth)
	{
		const TextureDesc& desc = read_depth.GetDesc();

		MSAO msao;

		// Load first element of projection matrix which is the cotangent of the horizontal FOV divided by 2.
		const float TanHalfFovH = 1.0f / camera.Projection.m[0][0];

		// Here we compute multipliers that convert the center depth value into (the reciprocal of)
		// sphere thicknesses at each sample location.  This assumes a maximum sample radius of 5
		// units, but since a sphere has no thickness at its extent, we don't need to sample that far
		// out.  Only samples whole integer offsets with distance less than 25 are used.  This means
		// that there is no sample at (3, 4) because its distance is exactly 25 (and has a thickness of 0.)

		// The shaders are set up to sample a circular region within a 5-pixel radius.
		const float ScreenspaceDiameter = 10.0f;

		// SphereDiameter = CenterDepth * ThicknessMultiplier.  This will compute the thickness of a sphere centered
		// at a specific depth.  The ellipsoid scale can stretch a sphere into an ellipsoid, which changes the
		// characteristics of the AO.
		// TanHalfFovH:  Radius of sphere in depth units if its center lies at Z = 1
		// ScreenspaceDiameter:  Diameter of sample sphere in pixel units
		// ScreenspaceDiameter / BufferWidth:  Ratio of the screen width that the sphere actually covers
		// Note about the "2.0f * ":  Diameter = 2 * Radius
		float ThicknessMultiplier = 2.0f * TanHalfFovH * ScreenspaceDiameter / desc.width;
		if (desc.array_size == 1)
		{
			ThicknessMultiplier *= 2.0f;
		}

		// This will transform a depth value from [0, thickness] to [0, 1].
		float InverseRangeFactor = 1.0f / ThicknessMultiplier;

		// The thicknesses are smaller for all off-center samples of the sphere.  Compute thicknesses relative
		// to the center sample.
		msao.xInvThicknessTable[0].x = InverseRangeFactor / SampleThickness[0];
		msao.xInvThicknessTable[0].y = InverseRangeFactor / SampleThickness[1];
		msao.xInvThicknessTable[0].z = InverseRangeFactor / SampleThickness[2];
		msao.xInvThicknessTable[0].w = InverseRangeFactor / SampleThickness[3];
		msao.xInvThicknessTable[1].x = InverseRangeFactor / SampleThickness[4];
		msao.xInvThicknessTable[1].y = InverseRangeFactor / SampleThickness[5];
		msao.xInvThicknessTable[1].z = InverseRangeFactor / SampleThickness[6];
		msao.xInvThicknessTable[1].w = InverseRangeFactor / SampleThickness[7];
		msao.xInvThicknessTable[2].x = InverseRangeFactor / SampleThickness[8];
		msao.xInvThicknessTable[2].y = InverseRangeFactor / SampleThickness[9];
		msao.xInvThicknessTable[2].z = InverseRangeFactor / SampleThickness[10];
		msao.xInvThicknessTable[2].w = InverseRangeFactor / SampleThickness[11];

		// These are the weights that are multiplied against the samples because not all samples are
		// equally important.  The farther the sample is from the center location, the less they matter.
		// We use the thickness of the sphere to determine the weight.  The scalars in front are the number
		// of samples with this weight because we sum the samples together before multiplying by the weight,
		// so as an aggregate all of those samples matter more.  After generating this table, the weights
		// are normalized.
		msao.xSampleWeightTable[0].x = 4.0f * SampleThickness[0];    // Axial
		msao.xSampleWeightTable[0].y = 4.0f * SampleThickness[1];    // Axial
		msao.xSampleWeightTable[0].z = 4.0f * SampleThickness[2];    // Axial
		msao.xSampleWeightTable[0].w = 4.0f * SampleThickness[3];    // Axial
		msao.xSampleWeightTable[1].x = 4.0f * SampleThickness[4];    // Diagonal
		msao.xSampleWeightTable[1].y = 8.0f * SampleThickness[5];    // L-shaped
		msao.xSampleWeightTable[1].z = 8.0f * SampleThickness[6];    // L-shaped
		msao.xSampleWeightTable[1].w = 8.0f * SampleThickness[7];    // L-shaped
		msao.xSampleWeightTable[2].x = 4.0f * SampleThickness[8];    // Diagonal
		msao.xSampleWeightTable[2].y = 8.0f * SampleThickness[9];    // L-shaped
		msao.xSampleWeightTable[2].z = 8.0f * SampleThickness[10];   // L-shaped
		msao.xSampleWeightTable[2].w = 4.0f * SampleThickness[11];   // Diagonal

		// If we aren't using all of the samples, delete their weights before we normalize.
#ifndef MSAO_SAMPLE_EXHAUSTIVELY
		msao.xSampleWeightTable[0].x = 0.0f;
		msao.xSampleWeightTable[0].z = 0.0f;
		msao.xSampleWeightTable[1].y = 0.0f;
		msao.xSampleWeightTable[1].w = 0.0f;
		msao.xSampleWeightTable[2].y = 0.0f;
#endif

		// Normalize the weights by dividing by the sum of all weights
		float totalWeight = 0.0f;
		totalWeight += msao.xSampleWeightTable[0].x;
		totalWeight += msao.xSampleWeightTable[0].y;
		totalWeight += msao.xSampleWeightTable[0].z;
		totalWeight += msao.xSampleWeightTable[0].w;
		totalWeight += msao.xSampleWeightTable[1].x;
		totalWeight += msao.xSampleWeightTable[1].y;
		totalWeight += msao.xSampleWeightTable[1].z;
		totalWeight += msao.xSampleWeightTable[1].w;
		totalWeight += msao.xSampleWeightTable[2].x;
		totalWeight += msao.xSampleWeightTable[2].y;
		totalWeight += msao.xSampleWeightTable[2].z;
		totalWeight += msao.xSampleWeightTable[2].w;
		msao.xSampleWeightTable[0].x /= totalWeight;
		msao.xSampleWeightTable[0].y /= totalWeight;
		msao.xSampleWeightTable[0].z /= totalWeight;
		msao.xSampleWeightTable[0].w /= totalWeight;
		msao.xSampleWeightTable[1].x /= totalWeight;
		msao.xSampleWeightTable[1].y /= totalWeight;
		msao.xSampleWeightTable[1].z /= totalWeight;
		msao.xSampleWeightTable[1].w /= totalWeight;
		msao.xSampleWeightTable[2].x /= totalWeight;
		msao.xSampleWeightTable[2].y /= totalWeight;
		msao.xSampleWeightTable[2].z /= totalWeight;
		msao.xSampleWeightTable[2].w /= totalWeight;

		msao.xInvSliceDimension.x = 1.0f / desc.width;
		msao.xInvSliceDimension.y = 1.0f / desc.height;
		msao.xRejectFadeoff = 1.0f / -RejectionFalloff;
		msao.xRcpAccentuation = 1.0f / (1.0f + Accentuation);

		device->BindDynamicConstantBuffer(msao, CBSLOT_MSAO, cmd);

		device->BindResource(&read_depth, 0, cmd);

		const GPUResource* uavs[] = {
			&write_result,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&write_result, write_result.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		if (desc.array_size == 1)
		{
			device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO], cmd);
			device->Dispatch((desc.width + 15) / 16, (desc.height + 15) / 16, 1, cmd);
		}
		else
		{
			device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO_INTERLEAVE], cmd);
			device->Dispatch((desc.width + 7) / 8, (desc.height + 7) / 8, desc.array_size, cmd);
		}

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&write_result, ResourceState::UNORDERED_ACCESS, write_result.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

	}; // end of lambda: msao_compute

	msao_compute(res.texture_ao_merged4, res.texture_lineardepth_tiled4);
	msao_compute(res.texture_ao_hq4, res.texture_lineardepth_downsize4);

	msao_compute(res.texture_ao_merged3, res.texture_lineardepth_tiled3);
	msao_compute(res.texture_ao_hq3, res.texture_lineardepth_downsize3);

	msao_compute(res.texture_ao_merged2, res.texture_lineardepth_tiled2);
	msao_compute(res.texture_ao_hq2, res.texture_lineardepth_downsize2);

	msao_compute(res.texture_ao_merged1, res.texture_lineardepth_tiled1);
	msao_compute(res.texture_ao_hq1, res.texture_lineardepth_downsize1);

	auto blur_and_upsample = [&](const Texture& Destination, const Texture& HiResDepth, const Texture& LoResDepth,
		const Texture* InterleavedAO, const Texture* HighQualityAO, const Texture* HiResAO)
	{
		const uint32_t LoWidth = LoResDepth.GetDesc().width;
		const uint32_t LoHeight = LoResDepth.GetDesc().height;
		const uint32_t HiWidth = HiResDepth.GetDesc().width;
		const uint32_t HiHeight = HiResDepth.GetDesc().height;

		if (HiResAO == nullptr)
		{
			if (HighQualityAO == nullptr)
			{
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE], cmd);
			}
			else
			{
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE_PREMIN], cmd);
			}
		}
		else
		{
			if (HighQualityAO == nullptr)
			{
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE_BLENDOUT], cmd);
			}
			else
			{
				device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MSAO_BLURUPSAMPLE_PREMIN_BLENDOUT], cmd);
			}
		}

		static float g_NoiseFilterTolerance = -3.0f;
		static float g_BlurTolerance = -5.0f;
		static float g_UpsampleTolerance = -7.0f;

		MSAO_UPSAMPLE msao_upsample;
		msao_upsample.InvLowResolution = float2(1.0f / LoWidth, 1.0f / LoHeight);
		msao_upsample.InvHighResolution = float2(1.0f / HiWidth, 1.0f / HiHeight);
		msao_upsample.kBlurTolerance = 1.0f - powf(10.0f, g_BlurTolerance) * 1920.0f / (float)LoWidth;
		msao_upsample.kBlurTolerance *= msao_upsample.kBlurTolerance;
		msao_upsample.kUpsampleTolerance = powf(10.0f, g_UpsampleTolerance);
		msao_upsample.NoiseFilterStrength = 1.0f / (powf(10.0f, g_NoiseFilterTolerance) + msao_upsample.kUpsampleTolerance);
		msao_upsample.StepSize = (float)lineardepth.GetDesc().width / (float)LoWidth;
		if (gg_msao_reference_far > 0.0f && camera.zFarP > gg_msao_reference_far)
		{
			// GGMAX 3.126: exactly the result of running with zFar = gg_msao_reference_far (k = zFar / ref):
			// every upsample weight and the noise filter scale by k (ratio unchanged), and the blur's
			// collinearity test is invariant when StepSize scales by k^2 as the zFar/z deltas scale by k.
			// The AO term itself (msaoCS) is a depth RATIO and does not depend on zFar.
			const float k = camera.zFarP / gg_msao_reference_far;
			msao_upsample.kUpsampleTolerance /= k;
			msao_upsample.NoiseFilterStrength *= k;
			msao_upsample.StepSize *= k * k;
		}
		device->PushConstants(&msao_upsample, sizeof(msao_upsample), cmd);

		device->BindUAV(&Destination, 0, cmd);
		device->BindResource(&LoResDepth, 0, cmd);
		device->BindResource(&HiResDepth, 1, cmd);
		if (InterleavedAO != nullptr)
		{
			device->BindResource(InterleavedAO, 2, cmd);
		}
		if (HighQualityAO != nullptr)
		{
			device->BindResource(HighQualityAO, 3, cmd);
		}
		if (HiResAO != nullptr)
		{
			device->BindResource(HiResAO, 4, cmd);
		}

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&Destination, Destination.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch((HiWidth + 2 + 15) / 16, (HiHeight + 2 + 15) / 16, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&Destination, ResourceState::UNORDERED_ACCESS, Destination.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
	};

	blur_and_upsample(
		res.texture_ao_smooth3,
		res.texture_lineardepth_downsize3,
		res.texture_lineardepth_downsize4,
		&res.texture_ao_merged4,
		&res.texture_ao_hq4,
		&res.texture_ao_merged3
	);

	blur_and_upsample(
		res.texture_ao_smooth2,
		res.texture_lineardepth_downsize2,
		res.texture_lineardepth_downsize3,
		&res.texture_ao_smooth3,
		&res.texture_ao_hq3,
		&res.texture_ao_merged2
	);

	blur_and_upsample(
		res.texture_ao_smooth1,
		res.texture_lineardepth_downsize1,
		res.texture_lineardepth_downsize2,
		&res.texture_ao_smooth2,
		&res.texture_ao_hq2,
		&res.texture_ao_merged1
	);

	blur_and_upsample(
		output,
		lineardepth,
		res.texture_lineardepth_downsize1,
		&res.texture_ao_smooth1,
		&res.texture_ao_hq1,
		nullptr
	);

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}
void CreateRTAOResources(RTAOResources& res, XMUINT2 resolution)
{
	res.frame = 0;

	TextureDesc desc;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;

	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.normals);
	device->SetName(&res.normals, "rtao_normals");

	desc.format = Format::R8_UNORM;
	device->CreateTexture(&desc, nullptr, &res.denoised);
	device->SetName(&res.denoised, "denoised");

	GPUBufferDesc bd;
	bd.stride = sizeof(uint);
	bd.size = bd.stride *
		((desc.width + 7) / 8) *
		((desc.height + 3) / 4);
	bd.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
	bd.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	device->CreateBuffer(&bd, nullptr, &res.tiles);
	device->SetName(&res.tiles, "rtao_tiles");
	device->CreateBuffer(&bd, nullptr, &res.metadata);
	device->SetName(&res.metadata, "rtao_metadata");

	desc.format = Format::R16G16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.scratch[0]);
	device->SetName(&res.scratch[0], "rtao_scratch[0]");
	device->CreateTexture(&desc, nullptr, &res.scratch[1]);
	device->SetName(&res.scratch[1], "rtao_scratch[1]");

	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.moments[0]);
	device->SetName(&res.moments[0], "rtao_moments[0]");
	device->CreateTexture(&desc, nullptr, &res.moments[1]);
	device->SetName(&res.moments[1], "rtao_moments[1]");
}
void Postprocess_RTAO(
	const RTAOResources& res,
	const Scene& scene,
	const Texture& lineardepth,
	const Texture& output,
	CommandList cmd,
	float range,
	float power
)
{
	if (!device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
		return;

	if (!scene.TLAS.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	device->EventBegin("Postprocess_RTAO", cmd);
	auto prof_range = wi::profiler::BeginRangeGPU("RTAO", cmd);

	if (res.frame == 0)
	{
		// Maybe we don't need to clear them all, but it's safer this way:
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.normals, res.normals.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[0], res.scratch[0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[1], res.scratch[1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[0], res.moments[0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[1], res.moments[1].desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
		device->ClearUAV(&res.normals, 0, cmd);
		device->ClearUAV(&res.scratch[0], 0, cmd);
		device->ClearUAV(&res.scratch[1], 0, cmd);
		device->ClearUAV(&res.moments[0], 0, cmd);
		device->ClearUAV(&res.moments[1], 0, cmd);
		for (auto& x : barriers)
		{
			std::swap(x.image.layout_before, x.image.layout_after);
		}
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	BindCommonResources(cmd);

	device->EventBegin("Raytrace", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTAO], cmd);

	const GPUResource* uavs[] = {
		&res.normals,
		&res.tiles
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	PostProcess postprocess = {};
	postprocess.resolution.x = output.desc.width / 2;
	postprocess.resolution.y = output.desc.height / 2;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	rtao_range = range;
	rtao_power = power;
	postprocess.params0.w = (float)res.frame;
	uint8_t instanceInclusionMask = 0xFF;
	std::memcpy(&postprocess.params1.x, &instanceInclusionMask, sizeof(instanceInclusionMask));
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.normals, res.normals.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.tiles, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&output, 0, cmd);

	device->Dispatch(
		(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.normals, ResourceState::UNORDERED_ACCESS, res.normals.desc.layout),
			GPUBarrier::Buffer(&res.tiles, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventEnd(cmd);

	int temporal_output = res.frame % 2;
	int temporal_history = 1 - temporal_output;

	// Denoise - Tile Classification:
	{
		device->EventBegin("Denoise - Tile Classification", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTAO_DENOISE_TILECLASSIFICATION], cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.normals, 0, cmd);
		device->BindResource(&res.tiles, 1, cmd);
		device->BindResource(&res.moments[temporal_history], 2, cmd);
		device->BindResource(&res.scratch[1], 3, cmd);

		const GPUResource* uavs[] = {
			&res.scratch[0],
			&res.moments[temporal_output],
			&res.metadata
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.scratch[0], res.scratch[0].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.moments[temporal_output], res.moments[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Buffer(&res.metadata, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.scratch[0], ResourceState::UNORDERED_ACCESS, res.scratch[0].desc.layout),
				GPUBarrier::Image(&res.moments[temporal_output], ResourceState::UNORDERED_ACCESS, res.moments[temporal_output].desc.layout),
				GPUBarrier::Buffer(&res.metadata, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE)
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Denoise - Spatial filtering:
	{
		device->EventBegin("Denoise - Filter", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTAO_DENOISE_FILTER], cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.normals, 0, cmd);
		device->BindResource(&res.metadata, 1, cmd);

		// pass0:
		{
			device->BindResource(&res.scratch[0], 2, cmd);
			const GPUResource* uavs[] = {
				&res.scratch[1],
				&res.denoised,
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.scratch[1], res.scratch[1].desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			postprocess.params1.x = 0;
			postprocess.params1.y = 1;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				1,
				cmd
			);
		}

		// pass1:
		{
			device->BindResource(&res.scratch[1], 2, cmd);
			const GPUResource* uavs[] = {
				&res.scratch[0],
				&res.denoised,
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.scratch[1], ResourceState::UNORDERED_ACCESS, res.scratch[1].desc.layout),
					GPUBarrier::Image(&res.scratch[0], res.scratch[0].desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			postprocess.params1.x = 1;
			postprocess.params1.y = 2;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				1,
				cmd
			);
		}

		// pass2:
		{
			device->BindResource(&res.scratch[0], 2, cmd);
			const GPUResource* uavs[] = {
				&res.scratch[1],
				&res.denoised,
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.scratch[0], ResourceState::UNORDERED_ACCESS, res.scratch[0].desc.layout),
					GPUBarrier::Image(&res.scratch[1], res.scratch[0].desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			postprocess.params1.x = 2;
			postprocess.params1.y = 4;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				1,
				cmd
			);
		}

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.scratch[1], ResourceState::UNORDERED_ACCESS, res.scratch[1].desc.layout),
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}
	res.frame++;

	Postprocess_Upsample_Bilateral(
		res.denoised,
		lineardepth,
		output,
		cmd,
		false,
		1.2f
	);

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}
void CreateRTDiffuseResources(RTDiffuseResources& res, XMUINT2 resolution)
{
	res.frame = 0;

	TextureDesc desc;
	desc.type = TextureDesc::Type::TEXTURE_2D;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;

	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_rayIndirectDiffuse);

	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_spatial);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[0]);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[1]);
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_spatial_variance);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal_variance[0]);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal_variance[1]);
}
void Postprocess_RTDiffuse(
	const RTDiffuseResources& res,
	const Scene& scene,
	const Texture& output,
	CommandList cmd,
	float range
)
{
	if (!device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
		return;

	if (!scene.TLAS.IsValid() && !scene.BVH.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	device->EventBegin("Postprocess_RTDiffuse", cmd);
	auto profilerRange = wi::profiler::BeginRangeGPU("RTDiffuse", cmd);

	int temporal_output = res.frame % 2;
	int temporal_history = 1 - temporal_output;

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_rayIndirectDiffuse, res.texture_rayIndirectDiffuse.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_spatial, res.texture_spatial.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_spatial_variance, res.texture_spatial_variance.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal[temporal_output], res.texture_temporal[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal_variance[temporal_output], res.texture_temporal_variance[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal[temporal_history], res.texture_temporal[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal_variance[temporal_history], res.texture_temporal_variance[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&res.texture_rayIndirectDiffuse, 0, cmd);
	device->ClearUAV(&res.texture_spatial, 0, cmd);
	device->ClearUAV(&res.texture_spatial_variance, 0, cmd);
	device->ClearUAV(&res.texture_temporal[temporal_output], 0, cmd);
	device->ClearUAV(&res.texture_temporal_variance[temporal_output], 0, cmd);
	if (res.frame == 0)
	{
		device->ClearUAV(&res.texture_temporal[temporal_history], 0, cmd);
		device->ClearUAV(&res.texture_temporal_variance[temporal_history], 0, cmd);
	}
	device->ClearUAV(&output, 0, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(&res.texture_rayIndirectDiffuse),
			GPUBarrier::Memory(&res.texture_spatial),
			GPUBarrier::Memory(&res.texture_spatial_variance),
			GPUBarrier::Memory(&res.texture_temporal[temporal_output]),
			GPUBarrier::Memory(&res.texture_temporal_variance[temporal_output]),
			GPUBarrier::Image(&res.texture_temporal[temporal_history], ResourceState::UNORDERED_ACCESS, res.texture_temporal[temporal_output].desc.layout),
			GPUBarrier::Image(&res.texture_temporal_variance[temporal_history], ResourceState::UNORDERED_ACCESS, res.texture_temporal_variance[temporal_output].desc.layout),
			GPUBarrier::Memory(&output),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	BindCommonResources(cmd);

	const TextureDesc& desc = output.desc;

	// Render half-res:
	PostProcess postprocess;
	postprocess.resolution.x = desc.width / 2;
	postprocess.resolution.y = desc.height / 2;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	rtdiffuse_range = range;
	rtdiffuse_frame = (float)res.frame;
	uint8_t instanceInclusionMask = 0xFF;
	std::memcpy(&postprocess.params1.x, &instanceInclusionMask, sizeof(instanceInclusionMask));

	{
		device->EventBegin("RTDiffuse - ray trace", cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTDIFFUSE], cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* uavs[] = {
			&res.texture_rayIndirectDiffuse,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_rayIndirectDiffuse.GetDesc().width + 7) / 8,
			(res.texture_rayIndirectDiffuse.GetDesc().height + 3) / 4,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_rayIndirectDiffuse, ResourceState::UNORDERED_ACCESS, res.texture_rayIndirectDiffuse.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Spatial pass:
	{
		device->EventBegin("RTDiffuse - spatial resolve", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTDIFFUSE_SPATIAL], cmd);

		const GPUResource* resarray[] = {
			&res.texture_rayIndirectDiffuse,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_spatial,
			&res.texture_spatial_variance,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_spatial.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_spatial.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_spatial, ResourceState::UNORDERED_ACCESS, res.texture_spatial.desc.layout),
				GPUBarrier::Image(&res.texture_spatial_variance, ResourceState::UNORDERED_ACCESS, res.texture_spatial_variance.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Temporal pass:
	{
		device->EventBegin("RTDiffuse - temporal resolve", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTDIFFUSE_TEMPORAL], cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_spatial,
			&res.texture_temporal[temporal_history],
			&res.texture_spatial_variance,
			&res.texture_temporal_variance[temporal_history],
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_temporal[temporal_output],
			&res.texture_temporal_variance[temporal_output],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_temporal[temporal_output].GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_temporal[temporal_output].GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_temporal[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_temporal[temporal_output].desc.layout),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_temporal_variance[temporal_output].desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Full res:
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Bilateral blur pass:
	{
		device->EventBegin("RTDiffuse - upsample", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTDIFFUSE_UPSAMPLE], cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_temporal[temporal_output],
			&res.texture_temporal_variance[temporal_output],
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(output.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(output.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	res.frame++;

	wi::profiler::EndRange(profilerRange);
	device->EventEnd(cmd);
}
void CreateSSGIResources(SSGIResources& res, XMUINT2 resolution)
{
	res.cleared = false;

	TextureDesc desc;
	desc.type = TextureDesc::Type::TEXTURE_2D;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	desc.format = Format::R11G11B10_FLOAT;

	resolution.x = AlignTo(resolution.x, 64u);
	resolution.y = AlignTo(resolution.y, 64u);

	desc.width = (resolution.x + 7) / 8;
	desc.height = (resolution.y + 7) / 8;
	desc.array_size = 16;
	desc.mip_levels = 4;
	desc.format = Format::R32_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_atlas_depth);
	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_atlas_color);

	desc.array_size = 1;
	desc.mip_levels = 4;
	desc.width = (resolution.x + 1) / 2;
	desc.height = (resolution.y + 1) / 2;
	desc.format = Format::R32_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_depth_mips);
	desc.format = Format::R16G16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_normal_mips);
	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_diffuse_mips);

	for (uint32_t i = 0; i < 4u; ++i)
	{
		int subresource_index;
		subresource_index = device->CreateSubresource(&res.texture_atlas_depth, SubresourceType::SRV, 0, 16, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_atlas_depth, SubresourceType::UAV, 0, 16, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_atlas_color, SubresourceType::SRV, 0, 16, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_atlas_color, SubresourceType::UAV, 0, 16, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_depth_mips, SubresourceType::SRV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_depth_mips, SubresourceType::UAV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_normal_mips, SubresourceType::SRV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_normal_mips, SubresourceType::UAV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_diffuse_mips, SubresourceType::SRV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_diffuse_mips, SubresourceType::UAV, 0, 1, i, 1);
		assert(subresource_index == i);
	}
}
void Postprocess_SSGI(
	const SSGIResources& res,
	const Texture& input,
	const Texture& input_depth,
	const Texture& input_normal,
	const Texture& output,
	CommandList cmd,
	float depthRejection
)
{
	device->EventBegin("Postprocess_SSGI", cmd);
	auto profilerRange = wi::profiler::BeginRangeGPU("SSGI", cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_atlas_depth, res.texture_atlas_depth.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_atlas_color, res.texture_atlas_color.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_depth_mips, res.texture_depth_mips.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_normal_mips, res.texture_normal_mips.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_diffuse_mips, res.texture_diffuse_mips.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	if (!res.cleared)
	{
		res.cleared = true;
		device->ClearUAV(&res.texture_atlas_depth, 0, cmd);
		device->ClearUAV(&res.texture_atlas_color, 0, cmd);
		device->ClearUAV(&res.texture_depth_mips, 0, cmd);
		device->ClearUAV(&res.texture_normal_mips, 0, cmd);
	}
	device->ClearUAV(&res.texture_diffuse_mips, 0, cmd);
	device->ClearUAV(&output, 0, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	BindCommonResources(cmd);

	PostProcess postprocess = {};

	{
		device->EventBegin("SSGI - deinterleave", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSGI_DEINTERLEAVE], cmd);

		device->BindResource(&input, 0, cmd);

		device->BindUAV(&res.texture_atlas_depth, 0, cmd, 0);
		device->BindUAV(&res.texture_atlas_depth, 1, cmd, 1);
		device->BindUAV(&res.texture_atlas_depth, 2, cmd, 2);
		device->BindUAV(&res.texture_atlas_depth, 3, cmd, 3);

		device->BindUAV(&res.texture_atlas_color, 4, cmd, 0);
		device->BindUAV(&res.texture_atlas_color, 5, cmd, 1);
		device->BindUAV(&res.texture_atlas_color, 6, cmd, 2);
		device->BindUAV(&res.texture_atlas_color, 7, cmd, 3);

		device->BindUAV(&res.texture_depth_mips, 8, cmd, 0);
		device->BindUAV(&res.texture_depth_mips, 9, cmd, 1);
		device->BindUAV(&res.texture_depth_mips, 10, cmd, 2);
		device->BindUAV(&res.texture_depth_mips, 11, cmd, 3);

		device->BindUAV(&res.texture_normal_mips, 12, cmd, 0);
		device->BindUAV(&res.texture_normal_mips, 13, cmd, 1);
		device->BindUAV(&res.texture_normal_mips, 14, cmd, 2);
		device->BindUAV(&res.texture_normal_mips, 15, cmd, 3);

		const TextureDesc& desc = res.texture_atlas_depth.GetDesc();
		device->Dispatch(
			desc.width >> 1,
			desc.height >> 1,
			1,
			cmd
		);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_atlas_depth, ResourceState::UNORDERED_ACCESS, res.texture_atlas_depth.desc.layout),
			GPUBarrier::Image(&res.texture_atlas_color, ResourceState::UNORDERED_ACCESS, res.texture_atlas_color.desc.layout),
			GPUBarrier::Image(&res.texture_depth_mips, ResourceState::UNORDERED_ACCESS, res.texture_depth_mips.desc.layout),
			GPUBarrier::Image(&res.texture_normal_mips, ResourceState::UNORDERED_ACCESS, res.texture_normal_mips.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	{
		device->EventBegin("SSGI - diffuse", cmd);

		postprocess.params0.w = 1.0f / depthRejection;

		// Wide sampling passes:
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSGI_WIDE], cmd);

		// 16x:
		{
			device->BindResource(&res.texture_atlas_depth, 0, cmd, 3);
			device->BindResource(&res.texture_atlas_color, 1, cmd, 3);
			device->BindResource(&res.texture_normal_mips, 2, cmd, 3);
			device->BindUAV(&res.texture_diffuse_mips, 0, cmd, 3);

			const TextureDesc& desc = res.texture_atlas_depth.GetDesc();

			postprocess.resolution.x = desc.width >> 3;
			postprocess.resolution.y = desc.height >> 3;
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 8; // range
			postprocess.params0.y = 2; // spread
			postprocess.params0.z = std::pow(1.0f / (postprocess.params0.x * postprocess.params0.y), 2.0f); // rangespread_rcp2
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + 15) / 16,
				(postprocess.resolution.y + 15) / 16,
				16,
				cmd
			);
		}
		// 8x:
		{
			device->BindResource(&res.texture_atlas_depth, 0, cmd, 2);
			device->BindResource(&res.texture_atlas_color, 1, cmd, 2);
			device->BindResource(&res.texture_normal_mips, 2, cmd, 2);
			device->BindUAV(&res.texture_diffuse_mips, 0, cmd, 2);

			const TextureDesc& desc = res.texture_atlas_depth.GetDesc();

			postprocess.resolution.x = desc.width >> 2;
			postprocess.resolution.y = desc.height >> 2;
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 4; // range
			postprocess.params0.y = 4; // spread
			postprocess.params0.z = std::pow(1.0f / (postprocess.params0.x * postprocess.params0.y), 2.0f); // rangespread_rcp2
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + 15) / 16,
				(postprocess.resolution.y + 15) / 16,
				16,
				cmd
			);
		}

		// Narrow sampling passes:
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSGI], cmd);

		// 4x:
		{
			device->BindResource(&res.texture_atlas_depth, 0, cmd, 1);
			device->BindResource(&res.texture_atlas_color, 1, cmd, 1);
			device->BindResource(&res.texture_normal_mips, 2, cmd, 1);
			device->BindUAV(&res.texture_diffuse_mips, 0, cmd, 1);

			const TextureDesc& desc = res.texture_atlas_depth.GetDesc();

			postprocess.resolution.x = desc.width >> 1u;
			postprocess.resolution.y = desc.height >> 1u;
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 2; // range
			postprocess.params0.y = 2; // spread
			postprocess.params0.z = std::pow(1.0f / (postprocess.params0.x * postprocess.params0.y), 2.0f); // rangespread_rcp2
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + 7) / 8,
				(postprocess.resolution.y + 7) / 8,
				16,
				cmd
			);
		}

		// 2x:
		{
			device->BindResource(&res.texture_atlas_depth, 0, cmd, 0);
			device->BindResource(&res.texture_atlas_color, 1, cmd, 0);
			device->BindResource(&res.texture_normal_mips, 2, cmd, 0);
			device->BindUAV(&res.texture_diffuse_mips, 0, cmd, 0);

			const TextureDesc& desc = res.texture_atlas_depth.GetDesc();

			postprocess.resolution.x = desc.width;
			postprocess.resolution.y = desc.height;
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 2; // range
			postprocess.params0.y = 2; // spread
			postprocess.params0.z = std::pow(1.0f / (postprocess.params0.x * postprocess.params0.y), 2.0f); // rangespread_rcp2
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + 7) / 8,
				(postprocess.resolution.y + 7) / 8,
				16,
				cmd
			);
		}

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_diffuse_mips, ResourceState::UNORDERED_ACCESS, res.texture_diffuse_mips.desc.layout, 3),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	{
		device->EventBegin("SSGI - upsample", cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSGI_UPSAMPLE_WIDE], cmd);

		// 16x -> 8x
		{
			device->BindResource(&res.texture_depth_mips, 0, cmd, 3);
			device->BindResource(&res.texture_normal_mips, 1, cmd, 3);
			device->BindResource(&res.texture_diffuse_mips, 2, cmd, 3);
			device->BindResource(&res.texture_depth_mips, 3, cmd, 2);
			device->BindResource(&res.texture_normal_mips, 4, cmd, 2);
			device->BindUAV(&res.texture_diffuse_mips, 0, cmd, 2);

			const TextureDesc& desc = res.texture_diffuse_mips.desc;
			postprocess.resolution.x = desc.width >> 2;
			postprocess.resolution.y = desc.height >> 2;
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 3; // range
			postprocess.params0.y = 2; // spread
			postprocess.params1.x = float(desc.width >> 3);
			postprocess.params1.y = float(desc.height >> 3);
			postprocess.params1.z = 1.0f / postprocess.params1.x;
			postprocess.params1.w = 1.0f / postprocess.params1.y;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				1,
				cmd
			);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.texture_diffuse_mips, ResourceState::UNORDERED_ACCESS, res.texture_diffuse_mips.desc.layout, 2),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}

		// 8x -> 4x
		{
			device->BindResource(&res.texture_depth_mips, 0, cmd, 2);
			device->BindResource(&res.texture_normal_mips, 1, cmd, 2);
			device->BindResource(&res.texture_diffuse_mips, 2, cmd, 2);
			device->BindResource(&res.texture_depth_mips, 3, cmd, 1);
			device->BindResource(&res.texture_normal_mips, 4, cmd, 1);
			device->BindUAV(&res.texture_diffuse_mips, 0, cmd, 1);

			const TextureDesc& desc = res.texture_diffuse_mips.desc;
			postprocess.resolution.x = desc.width >> 1;
			postprocess.resolution.y = desc.height >> 1;
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 2; // range
			postprocess.params0.y = 3; // spread
			postprocess.params1.x = float(desc.width >> 2);
			postprocess.params1.y = float(desc.height >> 2);
			postprocess.params1.z = 1.0f / postprocess.params1.x;
			postprocess.params1.w = 1.0f / postprocess.params1.y;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				1,
				cmd
			);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.texture_diffuse_mips, ResourceState::UNORDERED_ACCESS, res.texture_diffuse_mips.desc.layout, 1),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSGI_UPSAMPLE], cmd);

		// 4x -> 2x
		{
			device->BindResource(&res.texture_depth_mips, 0, cmd, 1);
			device->BindResource(&res.texture_normal_mips, 1, cmd, 1);
			device->BindResource(&res.texture_diffuse_mips, 2, cmd, 1);
			device->BindResource(&res.texture_depth_mips, 3, cmd, 0);
			device->BindResource(&res.texture_normal_mips, 4, cmd, 0);
			device->BindUAV(&res.texture_diffuse_mips, 0, cmd, 0);

			const TextureDesc& desc = res.texture_diffuse_mips.desc;
			postprocess.resolution.x = desc.width;
			postprocess.resolution.y = desc.height;
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 1; // range
			postprocess.params0.y = 2; // spread
			postprocess.params1.x = float(desc.width >> 1);
			postprocess.params1.y = float(desc.height >> 1);
			postprocess.params1.z = 1.0f / postprocess.params1.x;
			postprocess.params1.w = 1.0f / postprocess.params1.y;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				1,
				cmd
			);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.texture_diffuse_mips, ResourceState::UNORDERED_ACCESS, res.texture_diffuse_mips.desc.layout, 0),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}

		// 2x -> output
		{
			device->BindResource(&res.texture_depth_mips, 0, cmd, 0);
			device->BindResource(&res.texture_normal_mips, 1, cmd, 0);
			device->BindResource(&res.texture_diffuse_mips, 2, cmd, 0);
			device->BindResource(&input_depth, 3, cmd);
			device->BindResource(&input_normal, 4, cmd);
			device->BindUAV(&output, 0, cmd);

			const TextureDesc& desc = output.desc;
			postprocess.resolution.x = AlignTo(desc.width, 64u);	// align = uv correction!
			postprocess.resolution.y = AlignTo(desc.height, 64u);	// align = uv correction!
			postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
			postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
			postprocess.params0.x = 1; // range
			postprocess.params0.y = 1; // spread
			const TextureDesc& desc2 = res.texture_diffuse_mips.desc;
			postprocess.params1.x = float(desc2.width);
			postprocess.params1.y = float(desc2.height);
			postprocess.params1.z = 1.0f / postprocess.params1.x;
			postprocess.params1.w = 1.0f / postprocess.params1.y;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,  // dispatch is using desc size (unaligned!)
				(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE, // dispatch is using desc size (unaligned!)
				1,
				cmd
			);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(profilerRange);
	device->EventEnd(cmd);
}
void CreateRTReflectionResources(RTReflectionResources& res, XMUINT2 resolution)
{
	res.frame = 0;

	TextureDesc desc;
	desc.type = TextureDesc::Type::TEXTURE_2D;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;

	desc.format = Format::R16G16B16A16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_rayIndirectSpecular);
	device->CreateTexture(&desc, nullptr, &res.texture_rayDirectionPDF);
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_rayLengths);
	device->SetName(&res.texture_rayLengths, "ssr_rayLengths");

	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.format = Format::R16G16B16A16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_resolve);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[0]);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[1]);
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_resolve_variance);
	device->CreateTexture(&desc, nullptr, &res.texture_resolve_reprojectionDepth);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal_variance[0]);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal_variance[1]);
}
void Postprocess_RTReflection(
	const RTReflectionResources& res,
	const Scene& scene,
	const Texture& output,
	CommandList cmd,
	float range,
	float roughnessCutoff
)
{
	if (!device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
		return;

	if (!scene.TLAS.IsValid() && !scene.BVH.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	device->EventBegin("Postprocess_RTReflection", cmd);
	auto profilerRange = wi::profiler::BeginRangeGPU("RTReflection", cmd);

	BindCommonResources(cmd);

	const int temporal_output = res.frame % 2;
	const int temporal_history = 1 - temporal_output;

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_resolve, res.texture_resolve.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_resolve_variance, res.texture_resolve_variance.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_resolve_reprojectionDepth, res.texture_resolve_reprojectionDepth.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal[temporal_output], res.texture_temporal[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal_variance[temporal_output], res.texture_temporal_variance[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	if (res.frame == 0)
	{
		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_temporal[temporal_history], res.texture_temporal[temporal_history].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_history], res.texture_temporal_variance[temporal_history].desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
		device->ClearUAV(&res.texture_resolve, 0, cmd);
		device->ClearUAV(&res.texture_resolve_variance, 0, cmd);
		device->ClearUAV(&res.texture_resolve_reprojectionDepth, 0, cmd);
		device->ClearUAV(&res.texture_temporal[0], 0, cmd);
		device->ClearUAV(&res.texture_temporal[1], 0, cmd);
		device->ClearUAV(&res.texture_temporal_variance[0], 0, cmd);
		device->ClearUAV(&res.texture_temporal_variance[1], 0, cmd);
		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&res.texture_temporal[temporal_history], ResourceState::UNORDERED_ACCESS, res.texture_temporal[temporal_history].desc.layout),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_history], ResourceState::UNORDERED_ACCESS, res.texture_temporal_variance[temporal_history].desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
	}

	device->ClearUAV(&output, 0, cmd);

	const TextureDesc& desc = output.desc;

	// Render half-res:
	PostProcess postprocess;
	postprocess.resolution.x = desc.width / 2;
	postprocess.resolution.y = desc.height / 2;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	rtreflection_range = range;
	rtreflection_roughness_cutoff = roughnessCutoff;
	rtreflection_frame = (float)res.frame;
	uint8_t instanceInclusionMask = raytracing_inclusion_mask_reflection;
	std::memcpy(&postprocess.params1.x, &instanceInclusionMask, sizeof(instanceInclusionMask));

	{
		//device->EventBegin("RTReflection Raytrace pass", cmd);

#ifdef RTREFLECTION_WITH_RAYTRACING_PIPELINE
		device->BindRaytracingPipelineState(&RTPSO_reflection, cmd);
#else
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTREFLECTION], cmd);
#endif // RTREFLECTION_WITH_RAYTRACING_PIPELINE

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* uavs[] = {
			&res.texture_rayIndirectSpecular,
			&res.texture_rayDirectionPDF,
			&res.texture_rayLengths
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_rayIndirectSpecular, res.texture_rayIndirectSpecular.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_rayDirectionPDF, res.texture_rayDirectionPDF.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_rayLengths, res.texture_rayLengths.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

#ifdef RTREFLECTION_WITH_RAYTRACING_PIPELINE
		size_t shaderIdentifierSize = device->GetShaderIdentifierSize();
		GraphicsDevice::GPUAllocation shadertable_raygen = device->AllocateGPU(shaderIdentifierSize, cmd);
		GraphicsDevice::GPUAllocation shadertable_miss = device->AllocateGPU(shaderIdentifierSize, cmd);
		GraphicsDevice::GPUAllocation shadertable_hitgroup = device->AllocateGPU(shaderIdentifierSize, cmd);

		device->WriteShaderIdentifier(&RTPSO_reflection, 0, shadertable_raygen.data);
		device->WriteShaderIdentifier(&RTPSO_reflection, 1, shadertable_miss.data);
		device->WriteShaderIdentifier(&RTPSO_reflection, 2, shadertable_hitgroup.data);

		DispatchRaysDesc dispatchraysdesc;
		dispatchraysdesc.ray_generation.buffer = &shadertable_raygen.buffer;
		dispatchraysdesc.ray_generation.offset = shadertable_raygen.offset;
		dispatchraysdesc.ray_generation.size = shaderIdentifierSize;

		dispatchraysdesc.miss.buffer = &shadertable_miss.buffer;
		dispatchraysdesc.miss.offset = shadertable_miss.offset;
		dispatchraysdesc.miss.size = shaderIdentifierSize;
		dispatchraysdesc.miss.stride = shaderIdentifierSize;

		dispatchraysdesc.hit_group.buffer = &shadertable_hitgroup.buffer;
		dispatchraysdesc.hit_group.offset = shadertable_hitgroup.offset;
		dispatchraysdesc.hit_group.size = shaderIdentifierSize;
		dispatchraysdesc.hit_group.stride = shaderIdentifierSize;

		dispatchraysdesc.width = desc.width / 2;
		dispatchraysdesc.height = desc.height / 2;

		device->DispatchRays(&dispatchraysdesc, cmd);

#else

		device->Dispatch(
			(res.texture_rayIndirectSpecular.GetDesc().width + 7) / 8,
			(res.texture_rayIndirectSpecular.GetDesc().height + 3) / 4,
			1,
			cmd
		);

#endif // RTREFLECTION_WITH_RAYTRACING_PIPELINE

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_rayIndirectSpecular, ResourceState::UNORDERED_ACCESS, res.texture_rayIndirectSpecular.desc.layout),
				GPUBarrier::Image(&res.texture_rayDirectionPDF, ResourceState::UNORDERED_ACCESS, res.texture_rayDirectionPDF.desc.layout),
				GPUBarrier::Image(&res.texture_rayLengths, ResourceState::UNORDERED_ACCESS, res.texture_rayLengths.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		//device->EventEnd(cmd);
	}

	// Resolve pass:
	{
		device->EventBegin("RTReflection - spatial resolve", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_RESOLVE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_rayIndirectSpecular,
			&res.texture_rayDirectionPDF,
			&res.texture_rayLengths,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_resolve,
			&res.texture_resolve_variance,
			&res.texture_resolve_reprojectionDepth,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_resolve, res.texture_resolve.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_resolve_variance, res.texture_resolve_variance.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_resolve_reprojectionDepth, res.texture_resolve_reprojectionDepth.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(res.texture_resolve.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_resolve.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&res.texture_resolve, ResourceState::UNORDERED_ACCESS, res.texture_resolve.desc.layout),
				GPUBarrier::Image(&res.texture_resolve_variance, ResourceState::UNORDERED_ACCESS, res.texture_resolve_variance.desc.layout),
				GPUBarrier::Image(&res.texture_resolve_reprojectionDepth, ResourceState::UNORDERED_ACCESS, res.texture_resolve_reprojectionDepth.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Temporal pass:
	{
		device->EventBegin("RTReflection - temporal resolve", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_TEMPORAL], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_resolve,
			&res.texture_temporal[temporal_history],
			&res.texture_resolve_variance,
			&res.texture_temporal_variance[temporal_history],
			&res.texture_resolve_reprojectionDepth,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_temporal[temporal_output],
			&res.texture_temporal_variance[temporal_output],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_temporal[temporal_output], res.texture_temporal[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_output], res.texture_temporal_variance[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(res.texture_temporal[temporal_output].GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_temporal[temporal_output].GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_temporal[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_temporal[temporal_output].desc.layout),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_temporal_variance[temporal_output].desc.layout),
				GPUBarrier::Memory(&output),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Upscale to full-res:
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Bilateral blur pass:
	{
		device->EventBegin("RTReflection - upsample", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_UPSAMPLE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_temporal[temporal_output],
			&res.texture_temporal_variance[temporal_output],
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(output.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(output.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	res.frame++;

	wi::profiler::EndRange(profilerRange);
	device->EventEnd(cmd);
}
void CreateSSRResources(SSRResources& res, XMUINT2 resolution)
{
	res.frame = 0;

	TextureDesc tile_desc;
	tile_desc.type = TextureDesc::Type::TEXTURE_2D;
	tile_desc.width = (resolution.x + SSR_TILESIZE - 1) / SSR_TILESIZE;
	tile_desc.height = (resolution.y + SSR_TILESIZE - 1) / SSR_TILESIZE;
	tile_desc.format = Format::R16G16_FLOAT;
	tile_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	tile_desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tile_minmax_roughness);

	TextureDesc tile_desc2 = tile_desc;
	tile_desc2.height = resolution.y;
	device->CreateTexture(&tile_desc2, nullptr, &res.texture_tile_minmax_roughness_horizontal);

	GPUBufferDesc bufferdesc;
	bufferdesc.stride = sizeof(PostprocessTileStatistics);
	bufferdesc.size = bufferdesc.stride;
	bufferdesc.bind_flags = BindFlag::UNORDERED_ACCESS;
	bufferdesc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED | ResourceMiscFlag::INDIRECT_ARGS;
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tile_tracing_statistics);

	bufferdesc.stride = sizeof(uint);
	bufferdesc.size = tile_desc.width * tile_desc.height * bufferdesc.stride;
	bufferdesc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	bufferdesc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_tracing_earlyexit);
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_tracing_cheap);
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_tracing_expensive);

	TextureDesc desc;
	desc.type = TextureDesc::Type::TEXTURE_2D;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.format = Format::R16G16B16A16_FLOAT;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	device->CreateTexture(&desc, nullptr, &res.texture_rayIndirectSpecular);
	device->CreateTexture(&desc, nullptr, &res.texture_rayDirectionPDF);
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_rayLengths);
	device->SetName(&res.texture_rayLengths, "ssr_rayLengths");

	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.format = Format::R16G16B16A16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_resolve);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[0]);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[1]);
	desc.format = Format::R16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_resolve_variance);
	device->CreateTexture(&desc, nullptr, &res.texture_resolve_reprojectionDepth);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal_variance[0]);
	device->CreateTexture(&desc, nullptr, &res.texture_temporal_variance[1]);

	desc.width = (uint32_t)std::pow(2.0f, 1.0f + std::floor(std::log2((float)resolution.x / 2)));
	desc.height = (uint32_t)std::pow(2.0f, 1.0f + std::floor(std::log2((float)resolution.y / 2)));
	desc.format = Format::R32G32_FLOAT;
	desc.mip_levels = 1 + (uint32_t)std::floor(std::log2f(std::max((float)desc.width, (float)desc.height)));
	device->CreateTexture(&desc, nullptr, &res.texture_depth_hierarchy);

	for (uint32_t i = 0; i < desc.mip_levels; ++i)
	{
		int subresource_index;
		subresource_index = device->CreateSubresource(&res.texture_depth_hierarchy, SubresourceType::SRV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&res.texture_depth_hierarchy, SubresourceType::UAV, 0, 1, i, 1);
		assert(subresource_index == i);
	}
}
void Postprocess_SSR(
	const SSRResources& res,
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	float roughnessCutoff
)
{
	device->EventBegin("Postprocess_SSR", cmd);

	auto range = wi::profiler::BeginRangeGPU("SSR", cmd);

	BindCommonResources(cmd);

	const int temporal_output = res.frame % 2;
	const int temporal_history = 1 - temporal_output;

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_tile_minmax_roughness_horizontal, res.texture_tile_minmax_roughness_horizontal.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_tile_minmax_roughness, res.texture_tile_minmax_roughness.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_resolve, res.texture_resolve.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_resolve_variance, res.texture_resolve_variance.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_resolve_reprojectionDepth, res.texture_resolve_reprojectionDepth.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal[temporal_output], res.texture_temporal[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal_variance[temporal_output], res.texture_temporal_variance[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	if (res.frame == 0)
	{
		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_temporal[temporal_history], res.texture_temporal[temporal_history].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_history], res.texture_temporal_variance[temporal_history].desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
		device->ClearUAV(&res.texture_tile_minmax_roughness_horizontal, 0, cmd);
		device->ClearUAV(&res.texture_tile_minmax_roughness, 0, cmd);
		device->ClearUAV(&res.texture_resolve, 0, cmd);
		device->ClearUAV(&res.texture_resolve_variance, 0, cmd);
		device->ClearUAV(&res.texture_resolve_reprojectionDepth, 0, cmd);
		device->ClearUAV(&res.texture_temporal[0], 0, cmd);
		device->ClearUAV(&res.texture_temporal[1], 0, cmd);
		device->ClearUAV(&res.texture_temporal_variance[0], 0, cmd);
		device->ClearUAV(&res.texture_temporal_variance[1], 0, cmd);
		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&res.texture_temporal[temporal_history], ResourceState::UNORDERED_ACCESS, res.texture_temporal[temporal_history].desc.layout),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_history], ResourceState::UNORDERED_ACCESS, res.texture_temporal_variance[temporal_history].desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}
	}

	device->ClearUAV(&output, 0, cmd);

	PostprocessTileStatistics tile_stats = {};
	tile_stats.dispatch_earlyexit.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_earlyexit.ThreadGroupCountY = 1;
	tile_stats.dispatch_earlyexit.ThreadGroupCountZ = 1;
	tile_stats.dispatch_cheap.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_cheap.ThreadGroupCountY = 1;
	tile_stats.dispatch_cheap.ThreadGroupCountZ = 1;
	tile_stats.dispatch_expensive.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_expensive.ThreadGroupCountY = 1;
	tile_stats.dispatch_expensive.ThreadGroupCountZ = 1;
	device->UpdateBuffer(&res.buffer_tile_tracing_statistics, &tile_stats, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Buffer(&res.buffer_tile_tracing_statistics, ResourceState::COPY_DST, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	PostProcess postprocess;
	ssr_roughness_cutoff = roughnessCutoff;
	ssr_frame = (float)res.frame;

	// Compute tile classification (horizontal):
	{
		device->EventBegin("SSR - tile classification horizontal", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_TILEMAXROUGHNESS_HORIZONTAL], cmd);

		const GPUResource* uavs[] = {
			&res.texture_tile_minmax_roughness_horizontal,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_tile_minmax_roughness_horizontal.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_tile_minmax_roughness_horizontal.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_tile_minmax_roughness_horizontal, ResourceState::UNORDERED_ACCESS, res.texture_tile_minmax_roughness_horizontal.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Compute tile classification (vertical):
	{
		device->EventBegin("SSR - tile classification vertical", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_TILEMAXROUGHNESS_VERTICAL], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_tile_minmax_roughness_horizontal,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.buffer_tile_tracing_statistics,
			&res.buffer_tiles_tracing_earlyexit,
			&res.buffer_tiles_tracing_cheap,
			&res.buffer_tiles_tracing_expensive,
			&res.texture_tile_minmax_roughness,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_tile_minmax_roughness.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_tile_minmax_roughness.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_tile_minmax_roughness, ResourceState::UNORDERED_ACCESS, res.texture_tile_minmax_roughness.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Depth hierarchy:
	{
		device->EventBegin("SSR - depth hierarchy", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_DEPTHHIERARCHY], cmd);

		TextureDesc hierarchyDesc = res.texture_depth_hierarchy.GetDesc();

		{
			device->BindUAV(&res.texture_depth_hierarchy, 0, cmd, 0);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.texture_depth_hierarchy, res.texture_depth_hierarchy.desc.layout, ResourceState::UNORDERED_ACCESS, 0),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			postprocess.params0.x = (float)hierarchyDesc.width;
			postprocess.params0.y = (float)hierarchyDesc.height;
			postprocess.params0.z = 1.0f;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				std::max(1u, hierarchyDesc.width / POSTPROCESS_BLOCKSIZE),
				std::max(1u, hierarchyDesc.height / POSTPROCESS_BLOCKSIZE),
				1,
				cmd
			);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.texture_depth_hierarchy, ResourceState::UNORDERED_ACCESS, res.texture_depth_hierarchy.desc.layout, 0),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}

		for (uint32_t i = 1; i < hierarchyDesc.mip_levels; i++)
		{
			device->BindResource(&res.texture_depth_hierarchy, 0, cmd, i - 1);
			device->BindUAV(&res.texture_depth_hierarchy, 0, cmd, i);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.texture_depth_hierarchy, res.texture_depth_hierarchy.desc.layout, ResourceState::UNORDERED_ACCESS, i),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			hierarchyDesc.width /= 2;
			hierarchyDesc.height /= 2;

			hierarchyDesc.width = std::max(1u, hierarchyDesc.width);
			hierarchyDesc.height = std::max(1u, hierarchyDesc.height);

			postprocess.params0.x = (float)hierarchyDesc.width;
			postprocess.params0.y = (float)hierarchyDesc.height;
			postprocess.params0.z = 0.0f;
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->Dispatch(
				std::max(1u, (hierarchyDesc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE),
				std::max(1u, (hierarchyDesc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE),
				1,
				cmd
			);

			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.texture_depth_hierarchy, ResourceState::UNORDERED_ACCESS, res.texture_depth_hierarchy.desc.layout, i),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}
		}

		device->EventEnd(cmd);
	}

	const TextureDesc& desc = output.GetDesc();

	// Render half-res:
	postprocess.resolution.x = desc.width / 2;
	postprocess.resolution.y = desc.height / 2;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	ssr_roughness_cutoff = roughnessCutoff;
	ssr_frame = (float)res.frame;

	// Factor to scale ratio between hierarchy and trace pass
	postprocess.params1.x = (float)postprocess.resolution.x / (float)res.texture_depth_hierarchy.GetDesc().width;
	postprocess.params1.y = (float)postprocess.resolution.y / (float)res.texture_depth_hierarchy.GetDesc().height;
	postprocess.params1.z = 1.0f / postprocess.params1.x;
	postprocess.params1.w = 1.0f / postprocess.params1.y;

	// Raytrace pass:
	{
		device->EventBegin("SSR - ray trace", cmd);

		const GPUResource* resarray[] = {
			&res.texture_depth_hierarchy,
			&input,
			&res.buffer_tiles_tracing_earlyexit,
			&res.buffer_tiles_tracing_cheap,
			&res.buffer_tiles_tracing_expensive
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_rayIndirectSpecular,
			&res.texture_rayDirectionPDF,
			&res.texture_rayLengths
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&res.buffer_tile_tracing_statistics, ResourceState::UNORDERED_ACCESS, ResourceState::INDIRECT_ARGUMENT),
				GPUBarrier::Buffer(&res.buffer_tiles_tracing_earlyexit, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Buffer(&res.buffer_tiles_tracing_cheap, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Buffer(&res.buffer_tiles_tracing_expensive, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Image(&res.texture_rayIndirectSpecular, res.texture_rayIndirectSpecular.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_rayDirectionPDF, res.texture_rayDirectionPDF.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_rayLengths, res.texture_rayLengths.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_RAYTRACE_EARLYEXIT], cmd);
		device->DispatchIndirect(&res.buffer_tile_tracing_statistics, offsetof(PostprocessTileStatistics, dispatch_earlyexit), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_RAYTRACE_CHEAP], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_tracing_statistics, offsetof(PostprocessTileStatistics, dispatch_cheap), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_RAYTRACE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_tracing_statistics, offsetof(PostprocessTileStatistics, dispatch_expensive), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_rayIndirectSpecular, ResourceState::UNORDERED_ACCESS, res.texture_rayIndirectSpecular.desc.layout),
				GPUBarrier::Image(&res.texture_rayDirectionPDF, ResourceState::UNORDERED_ACCESS, res.texture_rayDirectionPDF.desc.layout),
				GPUBarrier::Image(&res.texture_rayLengths, ResourceState::UNORDERED_ACCESS, res.texture_rayLengths.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Resolve pass:
	{
		device->EventBegin("SSR - spatial resolve", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_RESOLVE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_rayIndirectSpecular,
			&res.texture_rayDirectionPDF,
			&res.texture_rayLengths,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_resolve,
			&res.texture_resolve_variance,
			&res.texture_resolve_reprojectionDepth,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_resolve.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_resolve.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_resolve, ResourceState::UNORDERED_ACCESS, res.texture_resolve.desc.layout),
				GPUBarrier::Image(&res.texture_resolve_variance, ResourceState::UNORDERED_ACCESS, res.texture_resolve_variance.desc.layout),
				GPUBarrier::Image(&res.texture_resolve_reprojectionDepth, ResourceState::UNORDERED_ACCESS, res.texture_resolve_reprojectionDepth.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Temporal pass:
	{
		device->EventBegin("SSR - temporal resolve", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_TEMPORAL], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_resolve,
			&res.texture_temporal[temporal_history],
			&res.texture_resolve_variance,
			&res.texture_temporal_variance[temporal_history],
			&res.texture_resolve_reprojectionDepth,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_temporal[temporal_output],
			&res.texture_temporal_variance[temporal_output],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_temporal[temporal_output].GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_temporal[temporal_output].GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_temporal[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_temporal[temporal_output].desc.layout),
				GPUBarrier::Image(&res.texture_temporal_variance[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_temporal_variance[temporal_output].desc.layout),
				GPUBarrier::Memory(&output),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Upscale to full-res:
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Bilateral blur pass:
	{
		device->EventBegin("SSR - upsample", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SSR_UPSAMPLE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&res.texture_temporal[temporal_output],
			&res.texture_temporal_variance[temporal_output],
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(output.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(output.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	res.frame++;

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void CreateRTShadowResources(RTShadowResources& res, XMUINT2 resolution)
{
	res.frame = 0;

	TextureDesc desc;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;

	desc.format = Format::R32G32B32A32_UINT;
	device->CreateTexture(&desc, nullptr, &res.raytraced);
	device->SetName(&res.raytraced, "raytraced");
	device->CreateTexture(&desc, nullptr, &res.temporal[0]);
	device->SetName(&res.temporal[0], "rtshadow_temporal[0]");
	device->CreateTexture(&desc, nullptr, &res.temporal[1]);
	device->SetName(&res.temporal[1], "rtshadow_temporal[1]");

	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.normals);
	device->SetName(&res.normals, "rtshadow_normals");

	GPUBufferDesc bd;
	bd.stride = sizeof(uint4);
	bd.size = bd.stride *
		((desc.width + 7) / 8) *
		((desc.height + 3) / 4);
	bd.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
	bd.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	device->CreateBuffer(&bd, nullptr, &res.tiles);
	device->SetName(&res.tiles, "rtshadow_tiles");
	device->CreateBuffer(&bd, nullptr, &res.metadata);
	device->SetName(&res.metadata, "rtshadow_metadata");

	for (int i = 0; i < 4; ++i)
	{
		desc.format = Format::R16G16_FLOAT;
		device->CreateTexture(&desc, nullptr, &res.scratch[i][0]);
		device->SetName(&res.scratch[i][0], "rtshadow_scratch[i][0]");
		device->CreateTexture(&desc, nullptr, &res.scratch[i][1]);
		device->SetName(&res.scratch[i][1], "rtshadow_scratch[i][1]");

		desc.format = Format::R11G11B10_FLOAT;
		device->CreateTexture(&desc, nullptr, &res.moments[i][0]);
		device->SetName(&res.moments[i][0], "rtshadow_moments[i][0]");
		device->CreateTexture(&desc, nullptr, &res.moments[i][1]);
		device->SetName(&res.moments[i][1], "rtshadow_moments[i][1]");
	}

	desc.format = Format::R8G8B8A8_UNORM;
	device->CreateTexture(&desc, nullptr, &res.denoised);
	device->SetName(&res.denoised, "rtshadow_denoised");
}
void Postprocess_RTShadow(
	const RTShadowResources& res,
	const Scene& scene,
	const GPUBuffer& entityTiles_Opaque,
	const Texture& lineardepth,
	const Texture& output,
	CommandList cmd
)
{
	if (!device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
		return;

	if (!scene.TLAS.IsValid() && !scene.BVH.IsValid())
		return;

	if (wi::jobsystem::IsBusy(raytracing_ctx))
		return;

	device->EventBegin("Postprocess_RTShadow", cmd);
	auto prof_range = wi::profiler::BeginRangeGPU("RTShadow", cmd);

	if (res.frame == 0)
	{
		// Maybe we don't need to clear them all, but it's safer this way:
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.raytraced, res.raytraced.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.temporal[0], res.temporal[0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.temporal[1], res.temporal[1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.denoised, res.denoised.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.normals, res.normals.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[0][0], res.scratch[0][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[0][1], res.scratch[0][1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[1][0], res.scratch[1][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[1][1], res.scratch[1][1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[2][0], res.scratch[2][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[2][1], res.scratch[2][1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[3][0], res.scratch[3][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.scratch[3][1], res.scratch[3][1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[0][0], res.moments[0][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[0][1], res.moments[0][1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[1][0], res.moments[1][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[1][1], res.moments[1][1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[2][0], res.moments[2][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[2][1], res.moments[2][1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[3][0], res.moments[3][0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.moments[3][1], res.moments[3][1].desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
		device->ClearUAV(&res.temporal[0], 0, cmd);
		device->ClearUAV(&res.temporal[1], 0, cmd);
		device->ClearUAV(&res.denoised, 0, cmd);
		device->ClearUAV(&res.scratch[0][0], 0, cmd);
		device->ClearUAV(&res.scratch[0][1], 0, cmd);
		device->ClearUAV(&res.scratch[1][0], 0, cmd);
		device->ClearUAV(&res.scratch[1][1], 0, cmd);
		device->ClearUAV(&res.scratch[2][0], 0, cmd);
		device->ClearUAV(&res.scratch[2][1], 0, cmd);
		device->ClearUAV(&res.scratch[3][0], 0, cmd);
		device->ClearUAV(&res.scratch[3][1], 0, cmd);
		device->ClearUAV(&res.moments[0][0], 0, cmd);
		device->ClearUAV(&res.moments[0][1], 0, cmd);
		device->ClearUAV(&res.moments[1][0], 0, cmd);
		device->ClearUAV(&res.moments[1][1], 0, cmd);
		device->ClearUAV(&res.moments[2][0], 0, cmd);
		device->ClearUAV(&res.moments[2][1], 0, cmd);
		device->ClearUAV(&res.moments[3][0], 0, cmd);
		device->ClearUAV(&res.moments[3][1], 0, cmd);
		for (auto& x : barriers)
		{
			std::swap(x.image.layout_before, x.image.layout_after);
		}
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	BindCommonResources(cmd);

	device->EventBegin("Raytrace", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTSHADOW], cmd);

	PostProcess postprocess = {};
	postprocess.resolution.x = res.raytraced.desc.width;
	postprocess.resolution.y = res.raytraced.desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.w = (float)res.frame;
	uint8_t instanceInclusionMask = raytracing_inclusion_mask_shadow;
	std::memcpy(&postprocess.params1.x, &instanceInclusionMask, sizeof(instanceInclusionMask));
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&res.raytraced,
		&res.normals,
		&res.tiles
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.raytraced, res.raytraced.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.normals, res.normals.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.tiles, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&output, 0, cmd);
	device->ClearUAV(&res.raytraced, 0, cmd);
	device->ClearUAV(&res.normals, 0, cmd);
	device->ClearUAV(&res.tiles, 0, cmd);
	device->Barrier(GPUBarrier::Memory(), cmd);

	device->Dispatch(
		(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.raytraced, ResourceState::UNORDERED_ACCESS, res.raytraced.desc.layout),
			GPUBarrier::Image(&res.normals, ResourceState::UNORDERED_ACCESS, res.normals.desc.layout),
			GPUBarrier::Buffer(&res.tiles, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventEnd(cmd);

	int temporal_output = res.frame % 2;
	int temporal_history = 1 - temporal_output;

	// Denoise - Tile Classification:
	{
		device->EventBegin("Denoise - Tile Classification", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTSHADOW_DENOISE_TILECLASSIFICATION], cmd);
		device->BindResource(&res.normals, 0, cmd);
		device->BindResource(&res.tiles, 2, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&res.metadata, ResourceState::SHADER_RESOURCE_COMPUTE, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.scratch[0][0], res.scratch[0][0].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.scratch[1][0], res.scratch[1][0].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.scratch[2][0], res.scratch[2][0].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.scratch[3][0], res.scratch[3][0].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.moments[0][temporal_output], res.moments[0][temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.moments[1][temporal_output], res.moments[1][temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.moments[2][temporal_output], res.moments[2][temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.moments[3][temporal_output], res.moments[3][temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		for (int i = 0; i < 4; ++i)
		{
			rtshadow_denoise_lightindex = float(i);
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->BindResource(&res.moments[i][temporal_history], 3, cmd);
			device->BindResource(&res.scratch[i][1], 4, cmd);

			const GPUResource* uavs[] = {
				&res.metadata,
				&res.scratch[i][0],
				&res.moments[i][temporal_output],
			};
			device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

			device->Dispatch(
				(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
				1,
				cmd
			);
		}

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&res.metadata, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE_COMPUTE),
				GPUBarrier::Image(&res.scratch[0][0], ResourceState::UNORDERED_ACCESS, res.scratch[0][0].desc.layout),
				GPUBarrier::Image(&res.scratch[1][0], ResourceState::UNORDERED_ACCESS, res.scratch[1][0].desc.layout),
				GPUBarrier::Image(&res.scratch[2][0], ResourceState::UNORDERED_ACCESS, res.scratch[2][0].desc.layout),
				GPUBarrier::Image(&res.scratch[3][0], ResourceState::UNORDERED_ACCESS, res.scratch[3][0].desc.layout),
				GPUBarrier::Image(&res.moments[0][temporal_output], ResourceState::UNORDERED_ACCESS, res.moments[0][temporal_output].desc.layout),
				GPUBarrier::Image(&res.moments[1][temporal_output], ResourceState::UNORDERED_ACCESS, res.moments[1][temporal_output].desc.layout),
				GPUBarrier::Image(&res.moments[2][temporal_output], ResourceState::UNORDERED_ACCESS, res.moments[2][temporal_output].desc.layout),
				GPUBarrier::Image(&res.moments[3][temporal_output], ResourceState::UNORDERED_ACCESS, res.moments[3][temporal_output].desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Denoise - Spatial filtering:
	{
		device->EventBegin("Denoise - Filter", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTSHADOW_DENOISE_FILTER], cmd);

		device->BindResource(&res.normals, 0, cmd);
		device->BindResource(&res.metadata, 1, cmd);

		// pass0:
		{
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.scratch[0][1], res.scratch[0][1].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[1][1], res.scratch[1][1].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[2][1], res.scratch[2][1].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[3][1], res.scratch[3][1].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.denoised, res.denoised.desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			postprocess.params1.x = 0;
			postprocess.params1.y = 1;

			for (int i = 0; i < 4; ++i)
			{
				rtshadow_denoise_lightindex = float(i);
				device->PushConstants(&postprocess, sizeof(postprocess), cmd);

				device->BindResource(&res.scratch[i][0], 2, cmd);
				const GPUResource* uavs[] = {
					&res.scratch[i][1],
					&res.denoised
				};
				device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

				device->Dispatch(
					(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
					(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
					1,
					cmd
				);
			}
		}

		// pass1:
		{
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.scratch[0][1], ResourceState::UNORDERED_ACCESS, res.scratch[0][1].desc.layout),
					GPUBarrier::Image(&res.scratch[1][1], ResourceState::UNORDERED_ACCESS, res.scratch[1][1].desc.layout),
					GPUBarrier::Image(&res.scratch[2][1], ResourceState::UNORDERED_ACCESS, res.scratch[2][1].desc.layout),
					GPUBarrier::Image(&res.scratch[3][1], ResourceState::UNORDERED_ACCESS, res.scratch[3][1].desc.layout),
					GPUBarrier::Image(&res.scratch[0][0], res.scratch[0][0].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[1][0], res.scratch[1][0].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[2][0], res.scratch[2][0].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[3][0], res.scratch[3][0].desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			postprocess.params1.x = 1;
			postprocess.params1.y = 2;

			for (int i = 0; i < 4; ++i)
			{
				rtshadow_denoise_lightindex = float(i);
				device->PushConstants(&postprocess, sizeof(postprocess), cmd);

				device->BindResource(&res.scratch[i][1], 2, cmd);
				const GPUResource* uavs[] = {
					&res.scratch[i][0],
					&res.denoised
				};
				device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

				device->Dispatch(
					(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
					(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
					1,
					cmd
				);
			}
		}

		// pass2:
		{
			{
				GPUBarrier barriers[] = {
					GPUBarrier::Image(&res.scratch[0][0], ResourceState::UNORDERED_ACCESS, res.scratch[0][0].desc.layout),
					GPUBarrier::Image(&res.scratch[1][0], ResourceState::UNORDERED_ACCESS, res.scratch[1][0].desc.layout),
					GPUBarrier::Image(&res.scratch[2][0], ResourceState::UNORDERED_ACCESS, res.scratch[2][0].desc.layout),
					GPUBarrier::Image(&res.scratch[3][0], ResourceState::UNORDERED_ACCESS, res.scratch[3][0].desc.layout),
					GPUBarrier::Image(&res.scratch[0][1], res.scratch[0][0].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[1][1], res.scratch[1][0].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[2][1], res.scratch[2][0].desc.layout, ResourceState::UNORDERED_ACCESS),
					GPUBarrier::Image(&res.scratch[3][1], res.scratch[3][0].desc.layout, ResourceState::UNORDERED_ACCESS),
				};
				device->Barrier(barriers, arraysize(barriers), cmd);
			}

			postprocess.params1.x = 2;
			postprocess.params1.y = 4;

			for (int i = 0; i < 4; ++i)
			{
				rtshadow_denoise_lightindex = float(i);
				device->PushConstants(&postprocess, sizeof(postprocess), cmd);

				device->BindResource(&res.scratch[i][0], 2, cmd);
				const GPUResource* uavs[] = {
					&res.scratch[i][1],
					&res.denoised
				};
				device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

				device->Dispatch(
					(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
					(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
					1,
					cmd
				);
			}
		}

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.scratch[0][1], ResourceState::UNORDERED_ACCESS, res.scratch[0][1].desc.layout),
				GPUBarrier::Image(&res.scratch[1][1], ResourceState::UNORDERED_ACCESS, res.scratch[1][1].desc.layout),
				GPUBarrier::Image(&res.scratch[2][1], ResourceState::UNORDERED_ACCESS, res.scratch[2][1].desc.layout),
				GPUBarrier::Image(&res.scratch[3][1], ResourceState::UNORDERED_ACCESS, res.scratch[3][1].desc.layout),
				GPUBarrier::Image(&res.denoised, ResourceState::UNORDERED_ACCESS, res.denoised.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}
	res.frame++;

	// Temporal pass:
	{
		device->EventBegin("Temporal Denoise", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTSHADOW_DENOISE_TEMPORAL], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.raytraced, 0, cmd);
		device->BindResource(&res.temporal[temporal_history], 1, cmd);
		device->BindResource(&res.denoised, 3, cmd);

		const GPUResource* uavs[] = {
			&res.temporal[temporal_output],
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.temporal[temporal_output], res.temporal[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.temporal[temporal_output], ResourceState::UNORDERED_ACCESS, res.temporal[temporal_output].desc.layout),
				GPUBarrier::Memory(&output),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	postprocess.resolution.x = output.desc.width;
	postprocess.resolution.y = output.desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = (float)res.raytraced.desc.width;
	postprocess.params0.y = (float)res.raytraced.desc.height;
	postprocess.params0.z = 1.0f / postprocess.params0.x;
	postprocess.params0.w = 1.0f / postprocess.params0.y;

	// Upsample pass:
	{
		device->EventBegin("Upsample", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTSHADOW_UPSAMPLE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.temporal[temporal_output], 0, cmd);
		device->BindResource(&lineardepth, 1, cmd, 1);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}
void CreateScreenSpaceShadowResources(ScreenSpaceShadowResources& res, XMUINT2 resolution)
{
	TextureDesc desc;
	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	desc.format = Format::R32G32B32A32_UINT;
	device->CreateTexture(&desc, nullptr, &res.lowres);
	device->SetName(&res.lowres, "lowres");
}
void Postprocess_ScreenSpaceShadow(
	const ScreenSpaceShadowResources& res,
	const GPUBuffer& entityTiles_Opaque,
	const Texture& lineardepth,
	const Texture& output,
	CommandList cmd,
	float range,
	uint32_t samplecount
)
{
	device->EventBegin("Postprocess_ScreenSpaceShadow", cmd);
	auto prof_range = wi::profiler::BeginRangeGPU("ScreenSpaceShadow", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SCREENSPACESHADOW], cmd);

	PostProcess postprocess;
	postprocess.resolution.x = res.lowres.desc.width;
	postprocess.resolution.y = res.lowres.desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = range;
	postprocess.params0.y = (float)samplecount;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&res.lowres,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.lowres, res.lowres.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->Dispatch(
		(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->ClearUAV(&output, 0, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.lowres, ResourceState::UNORDERED_ACCESS, res.lowres.desc.layout),
			GPUBarrier::Memory(&output),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	postprocess.resolution.x = output.desc.width;
	postprocess.resolution.y = output.desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = (float)res.lowres.desc.width;
	postprocess.params0.y = (float)res.lowres.desc.height;
	postprocess.params0.z = 1.0f / postprocess.params0.x;
	postprocess.params0.w = 1.0f / postprocess.params0.y;

	// Upsample pass:
	{
		device->EventBegin("Upsample", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_RTSHADOW_UPSAMPLE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.lowres, 0, cmd);
		device->BindResource(&lineardepth, 1, cmd, 1);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(postprocess.resolution.x + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(postprocess.resolution.y + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(prof_range);
	device->EventEnd(cmd);
}
void Postprocess_LightShafts(
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	const XMFLOAT2& center,
	float strength
)
{
	device->EventBegin("Postprocess_LightShafts", cmd);
	auto range = wi::profiler::BeginRangeGPU("LightShafts", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_LIGHTSHAFTS], cmd);

	device->BindResource(&input, 0, cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = 0.65f;		// density
	postprocess.params0.y = 0.25f;		// weight
	postprocess.params0.z = 0.945f;		// decay
	postprocess.params0.w = strength;	// exposure
	postprocess.params1.x = center.x;
	postprocess.params1.y = center.y;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void CreateDepthOfFieldResources(DepthOfFieldResources& res, XMUINT2 resolution)
{
	XMUINT2 tile_count = {};
	tile_count.x = (resolution.x + DEPTHOFFIELD_TILESIZE - 1) / DEPTHOFFIELD_TILESIZE;
	tile_count.y = (resolution.y + DEPTHOFFIELD_TILESIZE - 1) / DEPTHOFFIELD_TILESIZE;

	TextureDesc tile_desc;
	tile_desc.type = TextureDesc::Type::TEXTURE_2D;
	tile_desc.width = tile_count.x;
	tile_desc.height = tile_count.y;
	tile_desc.format = Format::R16G16_FLOAT;
	tile_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemax);
	device->CreateTexture(&tile_desc, nullptr, &res.texture_neighborhoodmax);
	tile_desc.format = Format::R16_FLOAT;
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemin);

	tile_desc.height = resolution.y;
	tile_desc.format = Format::R16G16_FLOAT;
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemax_horizontal);
	tile_desc.format = Format::R16_FLOAT;
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemin_horizontal);

	TextureDesc presort_desc;
	presort_desc.type = TextureDesc::Type::TEXTURE_2D;
	presort_desc.width = resolution.x / 2;
	presort_desc.height = resolution.y / 2;
	presort_desc.format = Format::R11G11B10_FLOAT;
	presort_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	device->CreateTexture(&presort_desc, nullptr, &res.texture_presort);
	device->CreateTexture(&presort_desc, nullptr, &res.texture_prefilter);
	device->CreateTexture(&presort_desc, nullptr, &res.texture_main);
	device->CreateTexture(&presort_desc, nullptr, &res.texture_postfilter);
	presort_desc.format = Format::R8_UNORM;
	device->CreateTexture(&presort_desc, nullptr, &res.texture_alpha1);
	device->CreateTexture(&presort_desc, nullptr, &res.texture_alpha2);


	GPUBufferDesc bufferdesc;
	bufferdesc.stride = sizeof(PostprocessTileStatistics);
	bufferdesc.size = bufferdesc.stride;
	bufferdesc.bind_flags = BindFlag::UNORDERED_ACCESS;
	bufferdesc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED | ResourceMiscFlag::INDIRECT_ARGS;
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tile_statistics);

	bufferdesc.stride = sizeof(uint);
	bufferdesc.size = tile_count.x * tile_count.y * bufferdesc.stride;
	bufferdesc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
	bufferdesc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_earlyexit);
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_cheap);
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_expensive);
}
void Postprocess_DepthOfField(
	const DepthOfFieldResources& res,
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	float coc_scale,
	float max_coc
)
{
	device->EventBegin("Postprocess_DepthOfField", cmd);
	auto range = wi::profiler::BeginRangeGPU("Depth of Field", cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_tilemax_horizontal, res.texture_tilemax_horizontal.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_tilemin_horizontal, res.texture_tilemin_horizontal.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_tilemax, res.texture_tilemax.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_tilemin, res.texture_tilemin.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_neighborhoodmax, res.texture_neighborhoodmax.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_presort, res.texture_presort.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_prefilter, res.texture_prefilter.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_main, res.texture_main.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_alpha1, res.texture_alpha1.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_postfilter, res.texture_postfilter.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_alpha2, res.texture_alpha2.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.buffer_tile_statistics, ResourceState::UNDEFINED, ResourceState::COPY_DST),
			GPUBarrier::Buffer(&res.buffer_tiles_earlyexit, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.buffer_tiles_cheap, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.buffer_tiles_expensive, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&res.texture_tilemax_horizontal, 0, cmd);
	device->ClearUAV(&res.texture_tilemin_horizontal, 0, cmd);
	device->ClearUAV(&res.texture_tilemax, 0, cmd);
	device->ClearUAV(&res.texture_tilemin, 0, cmd);
	device->ClearUAV(&res.texture_neighborhoodmax, 0, cmd);
	device->ClearUAV(&res.texture_presort, 0, cmd);
	device->ClearUAV(&res.texture_prefilter, 0, cmd);
	device->ClearUAV(&res.texture_main, 0, cmd);
	device->ClearUAV(&res.texture_alpha1, 0, cmd);
	device->ClearUAV(&res.texture_postfilter, 0, cmd);
	device->ClearUAV(&res.texture_alpha2, 0, cmd);
	device->ClearUAV(&output, 0, cmd);

	PostprocessTileStatistics tile_stats = {};
	tile_stats.dispatch_earlyexit.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_earlyexit.ThreadGroupCountY = 1;
	tile_stats.dispatch_earlyexit.ThreadGroupCountZ = 1;
	tile_stats.dispatch_cheap.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_cheap.ThreadGroupCountY = 1;
	tile_stats.dispatch_cheap.ThreadGroupCountZ = 1;
	tile_stats.dispatch_expensive.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_expensive.ThreadGroupCountY = 1;
	tile_stats.dispatch_expensive.ThreadGroupCountZ = 1;
	device->UpdateBuffer(&res.buffer_tile_statistics, &tile_stats, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(),
			GPUBarrier::Buffer(&res.buffer_tile_statistics, ResourceState::COPY_DST, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	dof_cocscale = coc_scale;
	dof_maxcoc = max_coc;

	// Compute tile max COC (horizontal):
	{
		device->EventBegin("TileMax - Horizontal", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_TILEMAXCOC_HORIZONTAL], cmd);

		const GPUResource* uavs[] = {
			&res.texture_tilemax_horizontal,
			&res.texture_tilemin_horizontal,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->Dispatch(
			(res.texture_tilemax_horizontal.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_tilemax_horizontal.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_tilemax_horizontal, ResourceState::UNORDERED_ACCESS, res.texture_tilemax_horizontal.desc.layout),
				GPUBarrier::Image(&res.texture_tilemin_horizontal, ResourceState::UNORDERED_ACCESS, res.texture_tilemin_horizontal.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Compute tile max COC (vertical):
	{
		device->EventBegin("TileMax - Vertical", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_TILEMAXCOC_VERTICAL], cmd);

		const GPUResource* resarray[] = {
			&res.texture_tilemax_horizontal,
			&res.texture_tilemin_horizontal
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_tilemax,
			&res.texture_tilemin,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_tilemax.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_tilemax.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_tilemax, ResourceState::UNORDERED_ACCESS, res.texture_tilemax.desc.layout),
				GPUBarrier::Image(&res.texture_tilemin, ResourceState::UNORDERED_ACCESS, res.texture_tilemin.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Compute max COC for each tiles' neighborhood
	{
		device->EventBegin("NeighborhoodMax", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_NEIGHBORHOODMAXCOC], cmd);

		const GPUResource* resarray[] = {
			&res.texture_tilemax,
			&res.texture_tilemin
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.buffer_tile_statistics,
			&res.buffer_tiles_earlyexit,
			&res.buffer_tiles_cheap,
			&res.buffer_tiles_expensive,
			&res.texture_neighborhoodmax
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_neighborhoodmax.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_neighborhoodmax.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&res.buffer_tile_statistics, ResourceState::UNORDERED_ACCESS, ResourceState::INDIRECT_ARGUMENT),
				GPUBarrier::Buffer(&res.buffer_tiles_earlyexit, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Buffer(&res.buffer_tiles_cheap, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Buffer(&res.buffer_tiles_expensive, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Image(&res.texture_neighborhoodmax, ResourceState::UNORDERED_ACCESS, res.texture_neighborhoodmax.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Switch to half res:
	postprocess.resolution.x = desc.width / 2;
	postprocess.resolution.y = desc.height / 2;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Prepass:
	{
		device->EventBegin("Prepass", cmd);

		const GPUResource* resarray[] = {
			&input,
			&res.texture_neighborhoodmax,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_presort,
			&res.texture_prefilter
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->BindResource(&res.buffer_tiles_earlyexit, 2, cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_PREPASS_EARLYEXIT], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_earlyexit), cmd);

		device->BindResource(&res.buffer_tiles_cheap, 2, cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_PREPASS], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_cheap), cmd);

		device->BindResource(&res.buffer_tiles_expensive, 2, cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_PREPASS], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_expensive), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_presort, ResourceState::UNORDERED_ACCESS, res.texture_presort.desc.layout),
				GPUBarrier::Image(&res.texture_prefilter, ResourceState::UNORDERED_ACCESS, res.texture_prefilter.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Main pass:
	{
		device->EventBegin("Main pass", cmd);

		const GPUResource* resarray[] = {
			&res.texture_neighborhoodmax,
			&res.texture_presort,
			&res.texture_prefilter,
			&res.buffer_tiles_earlyexit,
			&res.buffer_tiles_cheap,
			&res.buffer_tiles_expensive
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_main,
			&res.texture_alpha1
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_MAIN_EARLYEXIT], cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_earlyexit), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_MAIN_CHEAP], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_cheap), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_MAIN], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_expensive), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_main, ResourceState::UNORDERED_ACCESS, res.texture_main.desc.layout),
				GPUBarrier::Image(&res.texture_alpha1, ResourceState::UNORDERED_ACCESS, res.texture_alpha1.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Post filter:
	{
		device->EventBegin("Post filter", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_POSTFILTER], cmd);

		const GPUResource* resarray[] = {
			&res.texture_main,
			&res.texture_alpha1
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.texture_postfilter,
			&res.texture_alpha2
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_postfilter.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_postfilter.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_postfilter, ResourceState::UNORDERED_ACCESS, res.texture_postfilter.desc.layout),
				GPUBarrier::Image(&res.texture_alpha2, ResourceState::UNORDERED_ACCESS, res.texture_alpha2.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Switch to full res:
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Upsample pass:
	{
		device->EventBegin("Upsample pass", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DEPTHOFFIELD_UPSAMPLE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* resarray[] = {
			&input,
			&res.texture_postfilter,
			&res.texture_alpha2,
			&res.texture_neighborhoodmax
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Postprocess_Outline(
	const Texture& input,
	CommandList cmd,
	float threshold,
	float thickness,
	const XMFLOAT4& color
)
{
	device->EventBegin("Postprocess_Outline", cmd);
	auto range = wi::profiler::BeginRangeGPU("Outline", cmd);

	device->BindPipelineState(&PSO_outline, cmd);

	device->BindResource(&input, 0, cmd);

	PostProcess postprocess;
	postprocess.resolution.x = (uint)input.GetDesc().width;
	postprocess.resolution.y = (uint)input.GetDesc().height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = threshold;
	postprocess.params0.y = thickness;
	postprocess.params1.x = color.x;
	postprocess.params1.y = color.y;
	postprocess.params1.z = color.z;
	postprocess.params1.w = color.w;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->Draw(3, 0, cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void CreateMotionBlurResources(MotionBlurResources& res, XMUINT2 resolution)
{
	XMUINT2 tile_count = {};
	tile_count.x = (resolution.x + MOTIONBLUR_TILESIZE - 1) / MOTIONBLUR_TILESIZE;
	tile_count.y = (resolution.y + MOTIONBLUR_TILESIZE - 1) / MOTIONBLUR_TILESIZE;

	TextureDesc tile_desc;
	tile_desc.type = TextureDesc::Type::TEXTURE_2D;
	tile_desc.format = Format::R16G16_FLOAT;
	tile_desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;

	tile_desc.width = tile_count.x;
	tile_desc.height = tile_count.y;
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemax);
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemin);
	device->CreateTexture(&tile_desc, nullptr, &res.texture_neighborhoodmax);

	tile_desc.height = resolution.y;
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemax_horizontal);
	device->CreateTexture(&tile_desc, nullptr, &res.texture_tilemin_horizontal);


	GPUBufferDesc bufferdesc;
	bufferdesc.stride = sizeof(PostprocessTileStatistics);
	bufferdesc.size = bufferdesc.stride;
	bufferdesc.bind_flags = BindFlag::UNORDERED_ACCESS;
	bufferdesc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED | ResourceMiscFlag::INDIRECT_ARGS;
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tile_statistics);

	bufferdesc.stride = sizeof(uint);
	bufferdesc.size = tile_count.x * tile_count.y * bufferdesc.stride;
	bufferdesc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	bufferdesc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_earlyexit);
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_cheap);
	device->CreateBuffer(&bufferdesc, nullptr, &res.buffer_tiles_expensive);
}
void Postprocess_MotionBlur(
	float dt,
	const MotionBlurResources& res,
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	float strength
)
{
	device->EventBegin("Postprocess_MotionBlur", cmd);
	auto range = wi::profiler::BeginRangeGPU("MotionBlur", cmd);

	const TextureDesc& desc = output.GetDesc();

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_tilemax_horizontal, res.texture_tilemax_horizontal.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_tilemin_horizontal, res.texture_tilemin_horizontal.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_tilemax, res.texture_tilemax.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_tilemin, res.texture_tilemin.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_neighborhoodmax, res.texture_neighborhoodmax.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.buffer_tile_statistics, ResourceState::UNDEFINED, ResourceState::COPY_DST),
			GPUBarrier::Buffer(&res.buffer_tiles_earlyexit, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.buffer_tiles_cheap, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Buffer(&res.buffer_tiles_expensive, ResourceState::UNDEFINED, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&res.texture_tilemax_horizontal, 0, cmd);
	device->ClearUAV(&res.texture_tilemin_horizontal, 0, cmd);
	device->ClearUAV(&res.texture_tilemax, 0, cmd);
	device->ClearUAV(&res.texture_tilemin, 0, cmd);
	device->ClearUAV(&res.texture_neighborhoodmax, 0, cmd);
	device->ClearUAV(&output, 0, cmd);

	PostprocessTileStatistics tile_stats = {};
	tile_stats.dispatch_earlyexit.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_earlyexit.ThreadGroupCountY = 1;
	tile_stats.dispatch_earlyexit.ThreadGroupCountZ = 1;
	tile_stats.dispatch_cheap.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_cheap.ThreadGroupCountY = 1;
	tile_stats.dispatch_cheap.ThreadGroupCountZ = 1;
	tile_stats.dispatch_expensive.ThreadGroupCountX = 0; // shader atomic
	tile_stats.dispatch_expensive.ThreadGroupCountY = 1;
	tile_stats.dispatch_expensive.ThreadGroupCountZ = 1;
	device->UpdateBuffer(&res.buffer_tile_statistics, &tile_stats, cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(),
			GPUBarrier::Buffer(&res.buffer_tile_statistics, ResourceState::COPY_DST, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	motionblur_strength = dt > 0 ? (strength / 60.0f / dt) : 0; // align to shutter speed

	// Compute tile max velocities (horizontal):
	{
		device->EventBegin("TileMax - Horizontal", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_TILEMAXVELOCITY_HORIZONTAL], cmd);

		const GPUResource* uavs[] = {
			&res.texture_tilemax_horizontal,
			&res.texture_tilemin_horizontal,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->Dispatch(
			(res.texture_tilemax_horizontal.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_tilemax_horizontal.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_tilemax_horizontal, ResourceState::UNORDERED_ACCESS, res.texture_tilemax_horizontal.desc.layout),
				GPUBarrier::Image(&res.texture_tilemin_horizontal, ResourceState::UNORDERED_ACCESS, res.texture_tilemin_horizontal.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Compute tile max velocities (vertical):
	{
		device->EventBegin("TileMax - Vertical", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_TILEMAXVELOCITY_VERTICAL], cmd);

		device->BindResource(&res.texture_tilemax_horizontal, 0, cmd);
		device->BindResource(&res.texture_tilemin_horizontal, 1, cmd);

		const GPUResource* uavs[] = {
			&res.texture_tilemax,
			&res.texture_tilemin,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_tilemax.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_tilemax.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_tilemax, ResourceState::UNORDERED_ACCESS, res.texture_tilemax.desc.layout),
				GPUBarrier::Image(&res.texture_tilemin, ResourceState::UNORDERED_ACCESS, res.texture_tilemin.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Compute max velocities for each tiles' neighborhood
	{
		device->EventBegin("NeighborhoodMax", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_NEIGHBORHOODMAXVELOCITY], cmd);

		const GPUResource* resarray[] = {
			&res.texture_tilemax,
			&res.texture_tilemin
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&res.buffer_tile_statistics,
			&res.buffer_tiles_earlyexit,
			&res.buffer_tiles_cheap,
			&res.buffer_tiles_expensive,
			&res.texture_neighborhoodmax
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_neighborhoodmax.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_neighborhoodmax.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Buffer(&res.buffer_tile_statistics, ResourceState::UNORDERED_ACCESS, ResourceState::INDIRECT_ARGUMENT),
				GPUBarrier::Buffer(&res.buffer_tiles_earlyexit, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Buffer(&res.buffer_tiles_cheap, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Buffer(&res.buffer_tiles_expensive, ResourceState::UNORDERED_ACCESS, ResourceState::SHADER_RESOURCE),
				GPUBarrier::Image(&res.texture_neighborhoodmax, ResourceState::UNORDERED_ACCESS, res.texture_neighborhoodmax.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	// Tile jobs:
	{
		device->EventBegin("MotionBlur Jobs", cmd);

		const GPUResource* resarray[] = {
			&input,
			&res.texture_neighborhoodmax,
			&res.buffer_tiles_earlyexit,
			&res.buffer_tiles_cheap,
			&res.buffer_tiles_expensive,
		};
		device->BindResources(resarray, 0, arraysize(resarray), cmd);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_EARLYEXIT], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_earlyexit), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MOTIONBLUR_CHEAP], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_cheap), cmd);

		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MOTIONBLUR], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);
		device->DispatchIndirect(&res.buffer_tile_statistics, offsetof(PostprocessTileStatistics, dispatch_expensive), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void CreateAerialPerspectiveResources(AerialPerspectiveResources& res, XMUINT2 resolution)
{
	TextureDesc desc;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.width = resolution.x;
	desc.height = resolution.y;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	desc.format = Format::R16G16B16A16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_output);
	device->SetName(&res.texture_output, "texture_output");
}
void Postprocess_AerialPerspective(
	const AerialPerspectiveResources& res,
	CommandList cmd
)
{
	device->EventBegin("Postprocess_AerialPerspective", cmd);
	auto range = wi::profiler::BeginRangeGPU("Aerial Perspective", cmd);

	BindCommonResources(cmd);

	const TextureDesc& desc = res.texture_output.GetDesc();
	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Aerial Perspective render pass:
	{
		device->EventBegin("Aerial Perspective Render", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_AERIALPERSPECTIVE], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* uavs[] = {
			&res.texture_output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_output, res.texture_output.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(res.texture_output.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_output.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&res.texture_output, ResourceState::UNORDERED_ACCESS, res.texture_output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void CreateVolumetricCloudResources(VolumetricCloudResources& res, XMUINT2 resolution)
{
	res.ResetFrame();
	res.final_resolution = resolution;

	TextureDesc desc;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.width = resolution.x / 4;
	desc.height = resolution.y / 4;
	desc.format = Format::R16G16B16A16_FLOAT;
	desc.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
	device->CreateTexture(&desc, nullptr, &res.texture_cloudRender);
	device->SetName(&res.texture_cloudRender, "texture_cloudRender");
	desc.format = Format::R32G32_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_cloudDepth);
	device->SetName(&res.texture_cloudDepth, "texture_cloudDepth");

	desc.width = resolution.x / 2;
	desc.height = resolution.y / 2;
	desc.format = Format::R16G16B16A16_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_reproject[0]);
	device->SetName(&res.texture_reproject[0], "texture_reproject[0]");
	device->CreateTexture(&desc, nullptr, &res.texture_reproject[1]);
	device->SetName(&res.texture_reproject[1], "texture_reproject[1]");
	desc.format = Format::R32G32_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.texture_reproject_depth[0]);
	device->SetName(&res.texture_reproject_depth[0], "texture_reproject_depth[0]");
	device->CreateTexture(&desc, nullptr, &res.texture_reproject_depth[1]);
	device->SetName(&res.texture_reproject_depth[1], "texture_reproject_depth[1]");
	desc.format = Format::R8_UNORM;
	device->CreateTexture(&desc, nullptr, &res.texture_reproject_additional[0]);
	device->SetName(&res.texture_reproject_additional[0], "texture_reproject_additional[0]");
	device->CreateTexture(&desc, nullptr, &res.texture_reproject_additional[1]);
	device->SetName(&res.texture_reproject_additional[1], "texture_reproject_additional[1]");

	desc.format = Format::R8_UNORM;
	desc.swizzle = SwizzleFromString("rrr1");
	device->CreateTexture(&desc, nullptr, &res.texture_cloudMask);
	device->SetName(&res.texture_cloudMask, "texture_cloudMask");
}
void Postprocess_VolumetricClouds(
	const VolumetricCloudResources& res,
	CommandList cmd,
	const CameraComponent& camera,
	const CameraComponent& camera_previous,
	const CameraComponent& camera_reflection,
	const bool jitterEnabled,
	const Texture* weatherMapFirst,
	const Texture* weatherMapSecond
)
{
	device->EventBegin("Postprocess_VolumetricClouds", cmd);
	auto range = wi::profiler::BeginRangeGPU("Volumetric Clouds", cmd);

	// Disable Temporal AA and FSR2 jitter for clouds
	if (jitterEnabled)
	{
		CameraComponent camera_clouds = camera;
		camera_clouds.jitter = XMFLOAT2(0, 0);
		camera_clouds.UpdateCamera();

		CameraComponent camera_previous_clouds = camera_previous;
		camera_previous_clouds.jitter = XMFLOAT2(0, 0);
		camera_previous_clouds.UpdateCamera();

		BindCameraCB(camera_clouds, camera_previous_clouds, camera_reflection, cmd);
	}

	BindCommonResources(cmd);

	PostProcess postprocess;

	// Render quarter-res:
	postprocess.resolution.x = res.final_resolution.x / 4;
	postprocess.resolution.y = res.final_resolution.y / 4;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	volumetricclouds_frame = (float)res.frame;

	// Parse reproject info
	postprocess.params0.x = (float)res.texture_reproject[0].GetDesc().width;
	postprocess.params0.y = (float)res.texture_reproject[0].GetDesc().height;
	postprocess.params0.z = 1.0f / postprocess.params0.x;
	postprocess.params0.w = 1.0f / postprocess.params0.y;

	// Cloud render pass:
	{
		device->EventBegin("Volumetric Cloud Render", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_RENDER], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&texture_shapeNoise, 0, cmd);
		device->BindResource(&texture_detailNoise, 1, cmd);
		device->BindResource(&texture_curlNoise, 2, cmd);

		if (weatherMapFirst != nullptr)
		{
			device->BindResource(weatherMapFirst, 3, cmd);
		}
		else
		{
			device->BindResource(&texture_weatherMap, 3, cmd);
		}

		if (weatherMapSecond != nullptr)
		{
			device->BindResource(weatherMapSecond, 4, cmd);
		}
		else
		{
			device->BindResource(&texture_weatherMap, 4, cmd);
		}

		const GPUResource* uavs[] = {
			&res.texture_cloudRender,
			&res.texture_cloudDepth,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&res.texture_cloudRender, res.texture_cloudRender.desc.layout, ResourceState::UNORDERED_ACCESS),
				GPUBarrier::Image(&res.texture_cloudDepth, res.texture_cloudDepth.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch(
			(res.texture_cloudRender.GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_cloudRender.GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		device->EventEnd(cmd);
	}

	// Render half-res:
	postprocess.resolution.x = res.final_resolution.x / 2;
	postprocess.resolution.y = res.final_resolution.y / 2;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	int temporal_output = res.GetTemporalOutputIndex();
	int temporal_history = res.GetTemporalInputIndex();

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_cloudRender, ResourceState::UNORDERED_ACCESS, res.texture_cloudRender.desc.layout),
			GPUBarrier::Image(&res.texture_cloudDepth, ResourceState::UNORDERED_ACCESS, res.texture_cloudDepth.desc.layout),

			GPUBarrier::Image(&res.texture_reproject[temporal_output], res.texture_reproject[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_reproject_depth[temporal_output], res.texture_reproject_depth[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_reproject_additional[temporal_output], res.texture_reproject_additional[temporal_output].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_cloudMask, res.texture_cloudMask.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Cloud reprojection pass:
	{
		device->EventBegin("Volumetric Cloud Reproject", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_VOLUMETRICCLOUDS_REPROJECT], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.texture_cloudRender, 0, cmd);
		device->BindResource(&res.texture_cloudDepth, 1, cmd);
		device->BindResource(&res.texture_reproject[temporal_history], 2, cmd);
		device->BindResource(&res.texture_reproject_depth[temporal_history], 3, cmd);
		device->BindResource(&res.texture_reproject_additional[temporal_history], 4, cmd);

		const GPUResource* uavs[] = {
			&res.texture_reproject[temporal_output],
			&res.texture_reproject_depth[temporal_output],
			&res.texture_reproject_additional[temporal_output],
			&res.texture_cloudMask,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Dispatch(
			(res.texture_reproject[temporal_output].GetDesc().width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(res.texture_reproject[temporal_output].GetDesc().height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		device->EventEnd(cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_reproject[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_reproject[temporal_output].desc.layout),
			GPUBarrier::Image(&res.texture_reproject_depth[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_reproject_depth[temporal_output].desc.layout),
			GPUBarrier::Image(&res.texture_reproject_additional[temporal_output], ResourceState::UNORDERED_ACCESS, res.texture_reproject_additional[temporal_output].desc.layout),
			GPUBarrier::Image(&res.texture_cloudMask, ResourceState::UNORDERED_ACCESS, res.texture_cloudMask.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	// Rebind original cameras for other effects after this:
	BindCameraCB(camera, camera_previous, camera_reflection, cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Postprocess_VolumetricClouds_Upsample(
	const VolumetricCloudResources& res,
	CommandList cmd
)
{
	device->EventBegin("Postprocess_VolumetricClouds_Upsample", cmd);
	auto range = wi::profiler::BeginRangeGPU("Volumetric Clouds Upsample", cmd);

	BindCommonResources(cmd);

	PostProcess postprocess;
	volumetricclouds_frame = (float)res.frame;

	int temporal_output = res.GetTemporalOutputIndex();

	// Render full-res: (output)
	postprocess.resolution.x = res.final_resolution.x;
	postprocess.resolution.y = res.final_resolution.y;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;

	// Parse reproject info
	postprocess.params0.x = (float)res.texture_reproject[0].GetDesc().width;
	postprocess.params0.y = (float)res.texture_reproject[0].GetDesc().height;
	postprocess.params0.z = 1.0f / postprocess.params0.x;
	postprocess.params0.w = 1.0f / postprocess.params0.y;

	// Cloud upsample pass:
	{
		device->BindPipelineState(&PSO_volumetricclouds_upsample, cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&res.texture_reproject[temporal_output], 0, cmd);
		device->BindResource(&res.texture_reproject_depth[temporal_output], 1, cmd);

		device->Draw(3, 0, cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Postprocess_FXAA(
	const Texture& input,
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("Postprocess_FXAA", cmd);
	auto range = wi::profiler::BeginRangeGPU("FXAA", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FXAA], cmd);

	device->BindResource(&input, 0, cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	if (!gg_skip_output_clears) // GGMAX 3.185
		device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void CreateTemporalAAResources(TemporalAAResources& res, XMUINT2 resolution)
{
	res.frame = 0;

	TextureDesc desc;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
	desc.format = Format::R11G11B10_FLOAT;
	desc.width = resolution.x;
	desc.height = resolution.y;
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[0]);
	device->SetName(&res.texture_temporal[0], "TemporalAAResources::texture_temporal[0]");
	device->CreateTexture(&desc, nullptr, &res.texture_temporal[1]);
	device->SetName(&res.texture_temporal[1], "TemporalAAResources::texture_temporal[1]");
}
void Postprocess_TemporalAA(
	const TemporalAAResources& res,
	const Texture& input,
	CommandList cmd
)
{
	if (IsWireRender())
		return;
	device->EventBegin("Postprocess_TemporalAA", cmd);
	auto range = wi::profiler::BeginRangeGPU("Temporal AA Resolve", cmd);
	const bool first_frame = res.frame == 0;
	res.frame++;

	if (first_frame)
	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.texture_temporal[0], res.texture_temporal[0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.texture_temporal[1], res.texture_temporal[1].desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);

		device->ClearUAV(&res.texture_temporal[0], 0, cmd);
		device->ClearUAV(&res.texture_temporal[1], 0, cmd);

		std::swap(barriers[0].image.layout_before, barriers[0].image.layout_after);
		std::swap(barriers[1].image.layout_before, barriers[1].image.layout_after);
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_TEMPORALAA], cmd);

	device->BindResource(&input, 0, cmd); // input_current

	if (first_frame)
	{
		device->BindResource(&input, 1, cmd); // input_history
	}
	else
	{
		device->BindResource(res.GetHistory(), 1, cmd); // input_history
	}

	const TextureDesc& desc = res.texture_temporal[0].GetDesc();

	PostProcess postprocess = {};
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = first_frame ? 1.0f : 0.0f;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const Texture* output = res.GetCurrent();

	const GPUResource* uavs[] = {
		output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(output, output->GetDesc().layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->ClearUAV(output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(output, ResourceState::UNORDERED_ACCESS, output->GetDesc().layout), cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Postprocess_Sharpen(
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	float amount
)
{
	device->EventBegin("Postprocess_Sharpen", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_SHARPEN], cmd);

	device->BindResource(&input, 0, cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = amount;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	device->EventEnd(cmd);
}
void Postprocess_CRT(
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	float flicker_amount,
	float flicker_time,
	bool srgb
)
{
	ScopedGPUProfiling("Postprocess_CRT", cmd);
	device->EventBegin("Postprocess_CRT", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_CRT], cmd);

	device->BindResource(&input, 0, cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = std::sin(flicker_time) * flicker_amount;
	postprocess.params0.y = srgb ? 1.0f : 0.0f;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	device->EventEnd(cmd);
}
void Postprocess_Tonemap(
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	float exposure,
	float brightness,
	float contrast,
	float saturation,
	bool dither,
	const Texture* texture_colorgradinglut,
	const Texture* texture_distortion,
	const GPUBuffer* buffer_luminance,
	const Texture* texture_bloom,
	ColorSpace display_colorspace,
	Tonemap tonemap,
	const Texture* texture_distortion_overlay,
	float hdr_calibration
)
{
	if (!input.IsValid() || !output.IsValid())
	{
		assert(0);
		return;
	}

	device->EventBegin("Postprocess_Tonemap", cmd);
	// GGMAX 2.91: this runs UNCONDITIONALLY every frame (full-res ClearUAV + full-res dispatch)
	// and had a PIX marker but no profiler range, so it never showed in the panel.
	ScopedGPUProfiling("Postprocess_Tonemap", cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	if (!gg_skip_output_clears) // GGMAX 3.185
		device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_TONEMAP], cmd);

	const TextureDesc& desc = output.GetDesc();

	assert(texture_colorgradinglut == nullptr || texture_colorgradinglut->desc.type == TextureDesc::Type::TEXTURE_3D); // This must be a 3D lut

	XMHALF4 exposure_brightness_contrast_saturation = XMHALF4(exposure, brightness, contrast, saturation);

	PushConstantsTonemap tonemap_push = {};
	tonemap_push.resolution_rcp.x = 1.0f / desc.width;
	tonemap_push.resolution_rcp.y = 1.0f / desc.height;
	tonemap_push.exposure_brightness_contrast_saturation.x = uint(exposure_brightness_contrast_saturation.v);
	tonemap_push.exposure_brightness_contrast_saturation.y = uint(exposure_brightness_contrast_saturation.v >> 32ull);
	tonemap_push.flags_hdrcalibration = 0;
	if (dither)
	{
		tonemap_push.flags_hdrcalibration |= TONEMAP_FLAG_DITHER;
	}
	if (tonemap == Tonemap::ACES)
	{
		tonemap_push.flags_hdrcalibration |= TONEMAP_FLAG_ACES;
	}
	if (display_colorspace == ColorSpace::SRGB)
	{
		tonemap_push.flags_hdrcalibration |= TONEMAP_FLAG_SRGB;
		if (gg_tonemap_gamma22)
		{
			tonemap_push.flags_hdrcalibration |= TONEMAP_FLAG_GG_GAMMA22;	// GGMAX BR-0041
		}
	}
	tonemap_push.flags_hdrcalibration |= XMConvertFloatToHalf(hdr_calibration) << 16u;
	tonemap_push.texture_input = device->GetDescriptorIndex(&input, SubresourceType::SRV);
	tonemap_push.buffer_input_luminance = device->GetDescriptorIndex(buffer_luminance, SubresourceType::SRV);
	tonemap_push.texture_input_distortion = device->GetDescriptorIndex(texture_distortion, SubresourceType::SRV);
	tonemap_push.texture_input_distortion_overlay = device->GetDescriptorIndex(texture_distortion_overlay, SubresourceType::SRV);
	tonemap_push.texture_colorgrade_lookuptable = device->GetDescriptorIndex(texture_colorgradinglut, SubresourceType::SRV);
	tonemap_push.texture_bloom = device->GetDescriptorIndex(texture_bloom, SubresourceType::SRV);
	tonemap_push.texture_output = device->GetDescriptorIndex(&output, SubresourceType::UAV);
	device->PushConstants(&tonemap_push, sizeof(tonemap_push), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	device->EventEnd(cmd);
}

namespace fsr
{
#define A_CPU
#include "shaders/ffx-fsr/ffx_a.h"
#include "shaders/ffx-fsr/ffx_fsr1.h"
}
void Postprocess_FSR(
	const Texture& input,
	const Texture& temp,
	const Texture& output,
	CommandList cmd,
	float sharpness
)
{
	using namespace fsr;
	device->EventBegin("Postprocess_FSR", cmd);
	auto range = wi::profiler::BeginRangeGPU("Postprocess_FSR", cmd);

	const TextureDesc& desc = output.GetDesc();

	struct FSR
	{
		AU1 const0[4];
		AU1 const1[4];
		AU1 const2[4];
		AU1 const3[4];
	} fsr;

	// Upscaling:
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR_UPSCALING], cmd);

		FsrEasuCon(
			fsr.const0,
			fsr.const1,
			fsr.const2,
			fsr.const3,

			// current frame render resolution:
			static_cast<AF1>(input.desc.width),
			static_cast<AF1>(input.desc.height),

			// input container resolution:
			static_cast<AF1>(input.desc.width),
			static_cast<AF1>(input.desc.height),

			// upscaled-to-resolution:
			static_cast<AF1>(temp.desc.width),
			static_cast<AF1>(temp.desc.height)

		);
		device->BindDynamicConstantBuffer(fsr, CBSLOT_FSR, cmd);

		device->BindResource(&input, 0, cmd);

		const GPUResource* uavs[] = {
			&temp,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&temp, temp.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch((desc.width + 15) / 16, (desc.height + 15) / 16, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&temp, ResourceState::UNORDERED_ACCESS, temp.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

	}

	// Sharpen:
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR_SHARPEN], cmd);

		FsrRcasCon(fsr.const0, sharpness);
		device->BindDynamicConstantBuffer(fsr, CBSLOT_FSR, cmd);

		device->BindResource(&temp, 0, cmd);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

		device->Dispatch((desc.width + 15) / 16, (desc.height + 15) / 16, 1, cmd);

		{
			GPUBarrier barriers[] = {
				GPUBarrier::Memory(),
				GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
			};
			device->Barrier(barriers, arraysize(barriers), cmd);
		}

	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

namespace fsr2
{
#include "shaders/ffx-fsr2/ffx_core.h"
#include "shaders/ffx-fsr2/ffx_fsr1.h"
#include "shaders/ffx-fsr2/ffx_spd.h"
#include "shaders/ffx-fsr2/ffx_fsr2_callbacks_hlsl.h"
#include "shaders/ffx-fsr2/ffx_fsr2_common.h"
int32_t ffxFsr2GetJitterPhaseCount(int32_t renderWidth, int32_t displayWidth)
{
	const float basePhaseCount = 8.0f;
	const int32_t jitterPhaseCount = int32_t(basePhaseCount * pow((float(displayWidth) / renderWidth), 2.0f));
	return jitterPhaseCount;
}
static const int FFX_FSR2_MAXIMUM_BIAS_TEXTURE_WIDTH = 16;
static const int FFX_FSR2_MAXIMUM_BIAS_TEXTURE_HEIGHT = 16;
static const float ffxFsr2MaximumBias[] = {
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.876f,	1.809f,	1.772f,	1.753f,	1.748f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.869f,	1.801f,	1.764f,	1.745f,	1.739f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.976f,	1.841f,	1.774f,	1.737f,	1.716f,	1.71f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.914f,	1.784f,	1.716f,	1.673f,	1.649f,	1.641f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.793f,	1.676f,	1.604f,	1.562f,	1.54f,	1.533f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.802f,	1.619f,	1.536f,	1.492f,	1.467f,	1.454f,	1.449f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.812f,	1.575f,	1.496f,	1.456f,	1.432f,	1.416f,	1.408f,	1.405f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.555f,	1.479f,	1.438f,	1.413f,	1.398f,	1.387f,	1.381f,	1.379f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.812f,	1.555f,	1.474f,	1.43f,	1.404f,	1.387f,	1.376f,	1.368f,	1.363f,	1.362f,
	2.0f,	2.0f,	2.0f,	2.0f,	2.0f,	1.802f,	1.575f,	1.479f,	1.43f,	1.401f,	1.382f,	1.369f,	1.36f,	1.354f,	1.351f,	1.35f,
	2.0f,	2.0f,	1.976f,	1.914f,	1.793f,	1.619f,	1.496f,	1.438f,	1.404f,	1.382f,	1.367f,	1.357f,	1.349f,	1.344f,	1.341f,	1.34f,
	1.876f,	1.869f,	1.841f,	1.784f,	1.676f,	1.536f,	1.456f,	1.413f,	1.387f,	1.369f,	1.357f,	1.347f,	1.341f,	1.336f,	1.333f,	1.332f,
	1.809f,	1.801f,	1.774f,	1.716f,	1.604f,	1.492f,	1.432f,	1.398f,	1.376f,	1.36f,	1.349f,	1.341f,	1.335f,	1.33f,	1.328f,	1.327f,
	1.772f,	1.764f,	1.737f,	1.673f,	1.562f,	1.467f,	1.416f,	1.387f,	1.368f,	1.354f,	1.344f,	1.336f,	1.33f,	1.326f,	1.323f,	1.323f,
	1.753f,	1.745f,	1.716f,	1.649f,	1.54f,	1.454f,	1.408f,	1.381f,	1.363f,	1.351f,	1.341f,	1.333f,	1.328f,	1.323f,	1.321f,	1.32f,
	1.748f,	1.739f,	1.71f,	1.641f,	1.533f,	1.449f,	1.405f,	1.379f,	1.362f,	1.35f,	1.34f,	1.332f,	1.327f,	1.323f,	1.32f,	1.319f,

};
/// The value of Pi.
const float FFX_PI = 3.141592653589793f;
/// An epsilon value for floating point numbers.
const float FFX_EPSILON = 1e-06f;
// Lanczos
static float lanczos2(float value)
{
	return abs(value) < FFX_EPSILON ? 1.f : (sinf(FFX_PI * value) / (FFX_PI * value)) * (sinf(0.5f * FFX_PI * value) / (0.5f * FFX_PI * value));
}
// Calculate halton number for index and base.
static float halton(int32_t index, int32_t base)
{
	float f = 1.0f, result = 0.0f;

	for (int32_t currentIndex = index; currentIndex > 0;) {

		f /= (float)base;
		result = result + f * (float)(currentIndex % base);
		currentIndex = (uint32_t)(floorf((float)(currentIndex) / (float)(base)));
	}

	return result;
}
}
void CreateFSR2Resources(FSR2Resources& res, XMUINT2 render_resolution, XMUINT2 presentation_resolution)
{
	using namespace fsr2;
	res.fsr2_constants = {};

	res.fsr2_constants.renderSize[0] = render_resolution.x;
	res.fsr2_constants.renderSize[1] = render_resolution.y;
	res.fsr2_constants.displaySize[0] = presentation_resolution.x;
	res.fsr2_constants.displaySize[1] = presentation_resolution.y;
	res.fsr2_constants.displaySizeRcp[0] = 1.0f / presentation_resolution.x;
	res.fsr2_constants.displaySizeRcp[1] = 1.0f / presentation_resolution.y;

	TextureDesc desc;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R16G16B16A16_UNORM;
	bool success = device->CreateTexture(&desc, nullptr, &res.adjusted_color);
	assert(success);
	device->SetName(&res.adjusted_color, "fsr2::adjusted_color");

	desc.width = 1;
	desc.height = 1;
	desc.format = Format::R32G32_FLOAT;
	success = device->CreateTexture(&desc, nullptr, &res.exposure);
	assert(success);
	device->SetName(&res.exposure, "fsr2::exposure");

	desc.width = render_resolution.x / 2;
	desc.height = render_resolution.y / 2;
	desc.format = Format::R16_FLOAT;
	desc.mip_levels = 0;
	success = device->CreateTexture(&desc, nullptr, &res.luminance_current);
	assert(success);
	device->SetName(&res.luminance_current, "fsr2::luminance_current");
	for (uint32_t mip = 0; mip < res.luminance_current.desc.mip_levels; ++mip)
	{
		int subresource = device->CreateSubresource(&res.luminance_current, SubresourceType::UAV, 0, 1, mip, 1);
		assert(subresource == mip);
	}
	desc.mip_levels = 1;

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R8G8B8A8_UNORM;
	success = device->CreateTexture(&desc, nullptr, &res.luminance_history);
	assert(success);
	device->SetName(&res.luminance_history, "fsr2::luminance_history");

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R32_UINT;
	success = device->CreateTexture(&desc, nullptr, &res.previous_depth);
	assert(success);
	device->SetName(&res.previous_depth, "fsr2::previous_depth");

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R16_FLOAT;
	success = device->CreateTexture(&desc, nullptr, &res.dilated_depth);
	assert(success);
	device->SetName(&res.dilated_depth, "fsr2::dilated_depth");

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R16G16_FLOAT;
	success = device->CreateTexture(&desc, nullptr, &res.dilated_motion);
	assert(success);
	device->SetName(&res.dilated_motion, "fsr2::dilated_motion");

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R8G8_UNORM;
	success = device->CreateTexture(&desc, nullptr, &res.dilated_reactive);
	assert(success);
	device->SetName(&res.dilated_reactive, "fsr2::dilated_reactive");

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R8_UNORM;
	success = device->CreateTexture(&desc, nullptr, &res.disocclusion_mask);
	assert(success);
	device->SetName(&res.disocclusion_mask, "fsr2::disocclusion_mask");

	desc.width = render_resolution.x;
	desc.height = render_resolution.y;
	desc.format = Format::R8_UNORM;
	success = device->CreateTexture(&desc, nullptr, &res.reactive_mask);
	assert(success);
	device->SetName(&res.reactive_mask, "fsr2::reactive_mask");

	desc.width = presentation_resolution.x;
	desc.height = presentation_resolution.y;
	desc.format = Format::R11G11B10_FLOAT;
	success = device->CreateTexture(&desc, nullptr, &res.lock_status[0]);
	assert(success);
	device->SetName(&res.lock_status[0], "fsr2::lock_status[0]");
	success = device->CreateTexture(&desc, nullptr, &res.lock_status[1]);
	assert(success);
	device->SetName(&res.lock_status[1], "fsr2::lock_status[1]");

	desc.width = presentation_resolution.x;
	desc.height = presentation_resolution.y;
	desc.format = Format::R16G16B16A16_FLOAT;
	success = device->CreateTexture(&desc, nullptr, &res.output_internal[0]);
	assert(success);
	device->SetName(&res.output_internal[0], "fsr2::output_internal[0]");
	success = device->CreateTexture(&desc, nullptr, &res.output_internal[1]);
	assert(success);
	device->SetName(&res.output_internal[1], "fsr2::output_internal[1]");

	// generate the data for the LUT.
	const uint32_t lanczos2LutWidth = 128;
	int16_t lanczos2Weights[lanczos2LutWidth] = { };

	for (uint32_t currentLanczosWidthIndex = 0; currentLanczosWidthIndex < lanczos2LutWidth; currentLanczosWidthIndex++)
	{
		const float x = 2.0f * currentLanczosWidthIndex / float(lanczos2LutWidth - 1);
		const float y = lanczos2(x);
		lanczos2Weights[currentLanczosWidthIndex] = int16_t(roundf(y * 32767.0f));
	}

	desc.width = lanczos2LutWidth;
	desc.height = 1;
	desc.format = Format::R16_SNORM;
	SubresourceData initdata;
	initdata.data_ptr = lanczos2Weights;
	initdata.row_pitch = desc.width * sizeof(int16_t);
	success = device->CreateTexture(&desc, &initdata, &res.lanczos_lut);
	assert(success);
	device->SetName(&res.lanczos_lut, "fsr2::lanczos_lut");

	int16_t maximumBias[FFX_FSR2_MAXIMUM_BIAS_TEXTURE_WIDTH * FFX_FSR2_MAXIMUM_BIAS_TEXTURE_HEIGHT];
	for (uint32_t i = 0; i < FFX_FSR2_MAXIMUM_BIAS_TEXTURE_WIDTH * FFX_FSR2_MAXIMUM_BIAS_TEXTURE_HEIGHT; ++i)
	{
		maximumBias[i] = int16_t(roundf(ffxFsr2MaximumBias[i] / 2.0f * 32767.0f));
	}

	desc.width = (uint32_t)FFX_FSR2_MAXIMUM_BIAS_TEXTURE_WIDTH;
	desc.height = (uint32_t)FFX_FSR2_MAXIMUM_BIAS_TEXTURE_HEIGHT;
	desc.format = Format::R16_SNORM;
	initdata.data_ptr = maximumBias;
	initdata.row_pitch = desc.width * sizeof(int16_t);
	success = device->CreateTexture(&desc, &initdata, &res.maximum_bias_lut);
	assert(success);
	device->SetName(&res.maximum_bias_lut, "fsr2::maximum_bias_lut");

	desc.width = 1;
	desc.height = 1;
	desc.format = Format::R32_UINT;
	desc.bind_flags = BindFlag::UNORDERED_ACCESS;
	desc.layout = ResourceState::UNORDERED_ACCESS;
	success = device->CreateTexture(&desc, nullptr, &res.spd_global_atomic);
	assert(success);
	device->SetName(&res.spd_global_atomic, "fsr2::spd_global_atomic");


}
XMFLOAT2 FSR2Resources::GetJitter() const
{
	int32_t phaseCount = fsr2::ffxFsr2GetJitterPhaseCount(fsr2_constants.renderSize[0], fsr2_constants.displaySize[0]);
	float x = fsr2::halton((fsr2_constants.frameIndex % phaseCount) + 1, 2) - 0.5f;
	float y = fsr2::halton((fsr2_constants.frameIndex % phaseCount) + 1, 3) - 0.5f;
	x = 2 * x / (float)fsr2_constants.renderSize[0];
	y = -2 * y / (float)fsr2_constants.renderSize[1];
	return XMFLOAT2(x, y);
}
void Postprocess_FSR2(
	const FSR2Resources& res,
	const CameraComponent& camera,
	const Texture& input_pre_alpha,
	const Texture& input_post_alpha,
	const Texture& input_depth,
	const Texture& input_velocity,
	const Texture& output,
	CommandList cmd,
	float dt,
	float sharpness
)
{
	using namespace fsr2;
	device->EventBegin("Postprocess_FSR2", cmd);
	auto range = wi::profiler::BeginRangeGPU("Postprocess_FSR2", cmd);

	struct Fsr2SpdConstants
	{
		uint32_t                    mips;
		uint32_t                    numworkGroups;
		uint32_t                    workGroupOffset[2];
		uint32_t                    renderSize[2];
	};
	struct Fsr2RcasConstants
	{
		uint32_t                    rcasConfig[4];
	};

	FSR2Resources::Fsr2Constants& fsr2_constants = res.fsr2_constants;
	fsr2_constants.jitterOffset[0] = camera.jitter.x * fsr2_constants.renderSize[0] * 0.5f;
	fsr2_constants.jitterOffset[1] = camera.jitter.y * fsr2_constants.renderSize[1] * -0.5f;

	// compute the horizontal FOV for the shader from the vertical one.
	const float aspectRatio = (float)fsr2_constants.renderSize[0] / (float)fsr2_constants.renderSize[1];
	const float cameraAngleHorizontal = atan(tan(camera.fov / 2) * aspectRatio) * 2;
	fsr2_constants.tanHalfFOV = tanf(cameraAngleHorizontal * 0.5f);

	const bool inverted_depth = true;
	if (inverted_depth)
	{
		const float c = 0.0f;
		fsr2_constants.deviceToViewDepth[0] = c + FLT_EPSILON;
		fsr2_constants.deviceToViewDepth[1] = -1.00000000f;
		fsr2_constants.deviceToViewDepth[2] = 0.100000001f;
		fsr2_constants.deviceToViewDepth[3] = FLT_EPSILON;

	}
	else
	{
		const float c = -1.0f;
		fsr2_constants.deviceToViewDepth[0] = c - FLT_EPSILON;
		fsr2_constants.deviceToViewDepth[1] = -1.00000000f;
		fsr2_constants.deviceToViewDepth[2] = -0.200019985f;
		fsr2_constants.deviceToViewDepth[3] = FLT_EPSILON;
	}

	// To be updated if resource is larger than the actual image size
	fsr2_constants.depthClipUVScale[0] = float(fsr2_constants.renderSize[0]) / res.disocclusion_mask.desc.width;
	fsr2_constants.depthClipUVScale[1] = float(fsr2_constants.renderSize[1]) / res.disocclusion_mask.desc.height;
	fsr2_constants.postLockStatusUVScale[0] = float(fsr2_constants.displaySize[0]) / res.lock_status[0].desc.width;
	fsr2_constants.postLockStatusUVScale[1] = float(fsr2_constants.displaySize[1]) / res.lock_status[0].desc.height;
	fsr2_constants.reactiveMaskDimRcp[0] = 1.0f / float(res.reactive_mask.desc.width);
	fsr2_constants.reactiveMaskDimRcp[1] = 1.0f / float(res.reactive_mask.desc.height);
	fsr2_constants.downscaleFactor[0] = float(fsr2_constants.renderSize[0]) / float(fsr2_constants.displaySize[0]);
	fsr2_constants.downscaleFactor[1] = float(fsr2_constants.renderSize[1]) / float(fsr2_constants.displaySize[1]);
	static float preExposure = 0;
	fsr2_constants.preExposure = (preExposure != 0) ? preExposure : 1.0f;

	// motion vector data
	const bool enable_display_resolution_motion_vectors = false;
	const int32_t* motionVectorsTargetSize = enable_display_resolution_motion_vectors ? fsr2_constants.displaySize : fsr2_constants.renderSize;

	fsr2_constants.motionVectorScale[0] = 1;
	fsr2_constants.motionVectorScale[1] = 1;

	// Jitter cancellation is removed from here because it is baked into the velocity buffer already:

	//// compute jitter cancellation
	//const bool jitterCancellation = true;
	//if (jitterCancellation)
	//{
	//	//fsr2_constants.motionVectorJitterCancellation[0] = (res.jitterPrev.x - fsr2_constants.jitterOffset[0]) / motionVectorsTargetSize[0];
	//	//fsr2_constants.motionVectorJitterCancellation[1] = (res.jitterPrev.y - fsr2_constants.jitterOffset[1]) / motionVectorsTargetSize[1];
	//	fsr2_constants.motionVectorJitterCancellation[0] = res.jitterPrev.x - fsr2_constants.jitterOffset[0];
	//	fsr2_constants.motionVectorJitterCancellation[1] = res.jitterPrev.y - fsr2_constants.jitterOffset[1];

	//	res.jitterPrev.x = fsr2_constants.jitterOffset[0];
	//	res.jitterPrev.y = fsr2_constants.jitterOffset[1];
	//}


	// lock data, assuming jitter sequence length computation for now
	const int32_t jitterPhaseCount = ffxFsr2GetJitterPhaseCount(fsr2_constants.renderSize[0], fsr2_constants.displaySize[0]);

	static const float lockInitialLifetime = 1.0f;
	fsr2_constants.lockInitialLifetime = lockInitialLifetime;

	// init on first frame
	const bool resetAccumulation = fsr2_constants.frameIndex == 0;
	if (resetAccumulation || fsr2_constants.jitterPhaseCount == 0)
	{
		fsr2_constants.jitterPhaseCount = (float)jitterPhaseCount;
	}
	else
	{
		const int32_t jitterPhaseCountDelta = (int32_t)(jitterPhaseCount - fsr2_constants.jitterPhaseCount);
		if (jitterPhaseCountDelta > 0) {
			fsr2_constants.jitterPhaseCount++;
		}
		else if (jitterPhaseCountDelta < 0) {
			fsr2_constants.jitterPhaseCount--;
		}
	}

	const int32_t maxLockFrames = (int32_t)(fsr2_constants.jitterPhaseCount) + 1;
	fsr2_constants.lockTickDelta = lockInitialLifetime / maxLockFrames;

	// convert delta time to seconds and clamp to [0, 1].
	//context->constants.deltaTime = std::max(0.0f, std::min(1.0f, params->frameTimeDelta / 1000.0f));
	fsr2_constants.deltaTime = saturate(dt);

	fsr2_constants.frameIndex++;

	// shading change usage of the SPD mip levels.
	fsr2_constants.lumaMipLevelToUse = uint32_t(FFX_FSR2_SHADING_CHANGE_MIP_LEVEL);

	const float mipDiv = float(2 << fsr2_constants.lumaMipLevelToUse);
	fsr2_constants.lumaMipDimensions[0] = uint32_t(fsr2_constants.renderSize[0] / mipDiv);
	fsr2_constants.lumaMipDimensions[1] = uint32_t(fsr2_constants.renderSize[1] / mipDiv);
	fsr2_constants.lumaMipRcp = float(fsr2_constants.lumaMipDimensions[0] * fsr2_constants.lumaMipDimensions[1]) /
		float(fsr2_constants.renderSize[0] * fsr2_constants.renderSize[1]);

	// reactive mask bias
	const int32_t threadGroupWorkRegionDim = 8;
	const int32_t dispatchSrcX = (fsr2_constants.renderSize[0] + (threadGroupWorkRegionDim - 1)) / threadGroupWorkRegionDim;
	const int32_t dispatchSrcY = (fsr2_constants.renderSize[1] + (threadGroupWorkRegionDim - 1)) / threadGroupWorkRegionDim;
	const int32_t dispatchDstX = (fsr2_constants.displaySize[0] + (threadGroupWorkRegionDim - 1)) / threadGroupWorkRegionDim;
	const int32_t dispatchDstY = (fsr2_constants.displaySize[1] + (threadGroupWorkRegionDim - 1)) / threadGroupWorkRegionDim;

	// Auto exposure
	uint32_t dispatchThreadGroupCountXY[2];
	uint32_t workGroupOffset[2];
	uint32_t numWorkGroupsAndMips[2];
	uint32_t rectInfo[4] = { 0, 0, (uint32_t)fsr2_constants.renderSize[0], (uint32_t)fsr2_constants.renderSize[1] };
	SpdSetup(dispatchThreadGroupCountXY, workGroupOffset, numWorkGroupsAndMips, rectInfo);

	// downsample
	Fsr2SpdConstants luminancePyramidConstants;
	luminancePyramidConstants.numworkGroups = numWorkGroupsAndMips[0];
	luminancePyramidConstants.mips = numWorkGroupsAndMips[1];
	luminancePyramidConstants.workGroupOffset[0] = workGroupOffset[0];
	luminancePyramidConstants.workGroupOffset[1] = workGroupOffset[1];
	luminancePyramidConstants.renderSize[0] = fsr2_constants.renderSize[0];
	luminancePyramidConstants.renderSize[1] = fsr2_constants.renderSize[1];

	// compute the constants.
	Fsr2RcasConstants rcasConsts = {};
	const float sharpenessRemapped = (-2.0f * sharpness) + 2.0f;
	FsrRcasCon(rcasConsts.rcasConfig, sharpenessRemapped);

	const int r_idx = fsr2_constants.frameIndex % 2;
	const int rw_idx = (fsr2_constants.frameIndex + 1) % 2;

	const Texture& r_lock = res.lock_status[r_idx];
	const Texture& rw_lock = res.lock_status[rw_idx];
	const Texture& r_output = res.output_internal[r_idx];
	const Texture& rw_output = res.output_internal[rw_idx];

	if (resetAccumulation)
	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.adjusted_color, res.adjusted_color.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.luminance_current, res.luminance_current.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.luminance_history, res.luminance_history.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.exposure, res.exposure.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.previous_depth, res.previous_depth.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.dilated_depth, res.dilated_depth.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.dilated_motion, res.dilated_motion.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.dilated_reactive, res.dilated_reactive.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.disocclusion_mask, res.disocclusion_mask.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.reactive_mask, res.reactive_mask.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.output_internal[0], res.output_internal[0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.output_internal[1], res.output_internal[1].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.lock_status[0], res.lock_status[0].desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.lock_status[1], res.lock_status[1].desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);

		device->ClearUAV(&res.adjusted_color, 0, cmd);
		device->ClearUAV(&res.luminance_current, 0, cmd);
		device->ClearUAV(&res.luminance_history, 0, cmd);
		device->ClearUAV(&res.exposure, 0, cmd);
		device->ClearUAV(&res.previous_depth, 0, cmd);
		device->ClearUAV(&res.dilated_depth, 0, cmd);
		device->ClearUAV(&res.dilated_motion, 0, cmd);
		device->ClearUAV(&res.dilated_reactive, 0, cmd);
		device->ClearUAV(&res.disocclusion_mask, 0, cmd);
		device->ClearUAV(&res.reactive_mask, 0, cmd);
		device->ClearUAV(&res.output_internal[0], 0, cmd);
		device->ClearUAV(&res.output_internal[1], 0, cmd);
		device->ClearUAV(&res.spd_global_atomic, 0, cmd); // this is always in UAV state

		float clearValuesLockStatus[4]{};
		clearValuesLockStatus[LOCK_LIFETIME_REMAINING] = lockInitialLifetime * 2.0f;
		clearValuesLockStatus[LOCK_TEMPORAL_LUMA] = 0.0f;
		clearValuesLockStatus[LOCK_TRUST] = 1.0f;
		uint32_t clear_lock_pk = wi::math::Pack_R11G11B10_FLOAT(XMFLOAT3(clearValuesLockStatus[0], clearValuesLockStatus[1], clearValuesLockStatus[2]));
		device->ClearUAV(&res.lock_status[0], clear_lock_pk, cmd);
		device->ClearUAV(&res.lock_status[1], clear_lock_pk, cmd);

		for (int i = 0; i < arraysize(barriers); ++i)
		{
			std::swap(barriers[i].image.layout_before, barriers[i].image.layout_after);
		}
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(),
			GPUBarrier::Image(&res.reactive_mask, res.reactive_mask.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.luminance_current, res.luminance_current.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.exposure, res.exposure.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventBegin("Autogen reactive mask", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_AUTOGEN_REACTIVE_PASS], cmd);

		device->BindResource(&input_pre_alpha, 0, cmd);
		device->BindResource(&input_post_alpha, 1, cmd);
		device->BindUAV(&res.reactive_mask, 0, cmd);

		struct Fsr2GenerateReactiveConstants
		{
			float       scale;
			float       threshold;
			float       binaryValue;
			uint32_t    flags;
		};
		Fsr2GenerateReactiveConstants constants = {};
		static float scale = 0.5f;
		static float threshold = 0.2f;
		static float binaryValue = 0.9f;
		constants.scale = scale;
		constants.threshold = threshold;
		constants.binaryValue = binaryValue;
		constants.flags = 0;
		constants.flags |= FFX_FSR2_AUTOREACTIVEFLAGS_APPLY_TONEMAP;
		//constants.flags |= FFX_FSR2_AUTOREACTIVEFLAGS_APPLY_INVERSETONEMAP;
		//constants.flags |= FFX_FSR2_AUTOREACTIVEFLAGS_USE_COMPONENTS_MAX;
		//constants.flags |= FFX_FSR2_AUTOREACTIVEFLAGS_APPLY_THRESHOLD;
		device->BindDynamicConstantBuffer(constants, 0, cmd);

		const int32_t threadGroupWorkRegionDim = 8;
		const int32_t dispatchSrcX = (fsr2_constants.renderSize[0] + (threadGroupWorkRegionDim - 1)) / threadGroupWorkRegionDim;
		const int32_t dispatchSrcY = (fsr2_constants.renderSize[1] + (threadGroupWorkRegionDim - 1)) / threadGroupWorkRegionDim;

		device->Dispatch(dispatchSrcX, dispatchSrcY, 1, cmd);
	}
	device->EventEnd(cmd);

	device->BindDynamicConstantBuffer(fsr2_constants, 0, cmd);
	device->BindSampler(&samplers[SAMPLER_POINT_CLAMP], 0, cmd);
	device->BindSampler(&samplers[SAMPLER_LINEAR_CLAMP], 1, cmd);

	device->EventBegin("Luminance pyramid", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_COMPUTE_LUMINANCE_PYRAMID_PASS], cmd);

		device->BindResource(&input_post_alpha, 0, cmd);
		device->BindUAV(&res.spd_global_atomic, 0, cmd);
		device->BindUAV(&res.luminance_current, 1, cmd, fsr2_constants.lumaMipLevelToUse);
		device->BindUAV(&res.luminance_current, 2, cmd, 5);
		device->BindUAV(&res.exposure, 3, cmd);

		device->BindDynamicConstantBuffer(luminancePyramidConstants, 1, cmd);

		device->Dispatch(dispatchThreadGroupCountXY[0], dispatchThreadGroupCountXY[1], 1, cmd);
	}
	device->EventEnd(cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.exposure, ResourceState::UNORDERED_ACCESS, res.exposure.desc.layout),
			GPUBarrier::Image(&res.luminance_current, ResourceState::UNORDERED_ACCESS, res.luminance_current.desc.layout),

			GPUBarrier::Image(&res.previous_depth, res.previous_depth.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.adjusted_color, res.adjusted_color.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.luminance_history, res.luminance_history.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventBegin("Adjust input color", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_PREPARE_INPUT_COLOR_PASS], cmd);

		device->BindResource(&input_post_alpha, 0, cmd);
		device->BindResource(&res.exposure, 1, cmd);
		device->BindUAV(&res.previous_depth, 0, cmd);
		device->BindUAV(&res.adjusted_color, 1, cmd);
		device->BindUAV(&res.luminance_history, 2, cmd);

		device->Dispatch(dispatchSrcX, dispatchSrcY, 1, cmd);
	}
	device->EventEnd(cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.reactive_mask, ResourceState::UNORDERED_ACCESS, res.reactive_mask.desc.layout),
			GPUBarrier::Image(&res.adjusted_color, ResourceState::UNORDERED_ACCESS, res.adjusted_color.desc.layout),
			GPUBarrier::Image(&res.luminance_history, ResourceState::UNORDERED_ACCESS, res.luminance_history.desc.layout),

			GPUBarrier::Image(&res.dilated_depth, res.dilated_depth.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.dilated_motion, res.dilated_motion.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.dilated_reactive, res.dilated_reactive.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventBegin("Reconstruct and dilate", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_RECONSTRUCT_PREVIOUS_DEPTH_PASS], cmd);

		device->BindResource(&input_velocity, 0, cmd);
		device->BindResource(&input_depth, 1, cmd);
		device->BindResource(&res.reactive_mask, 2, cmd);
		device->BindResource(&input_post_alpha, 3, cmd);
		device->BindResource(&res.adjusted_color, 4, cmd);
		device->BindUAV(&res.previous_depth, 0, cmd);
		device->BindUAV(&res.dilated_motion, 1, cmd);
		device->BindUAV(&res.dilated_depth, 2, cmd);
		device->BindUAV(&res.dilated_reactive, 3, cmd);

		device->Dispatch(dispatchSrcX, dispatchSrcY, 1, cmd);
	}
	device->EventEnd(cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&res.previous_depth, ResourceState::UNORDERED_ACCESS, res.previous_depth.desc.layout),
			GPUBarrier::Image(&res.dilated_depth, ResourceState::UNORDERED_ACCESS, res.dilated_depth.desc.layout),
			GPUBarrier::Image(&res.dilated_motion, ResourceState::UNORDERED_ACCESS, res.dilated_motion.desc.layout),
			GPUBarrier::Image(&res.dilated_reactive, ResourceState::UNORDERED_ACCESS, res.dilated_reactive.desc.layout),

			GPUBarrier::Image(&rw_lock, rw_lock.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&res.disocclusion_mask, res.disocclusion_mask.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventBegin("Depth clip", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_DEPTH_CLIP_PASS], cmd);

		device->BindResource(&res.previous_depth, 0, cmd);
		device->BindResource(&res.dilated_motion, 1, cmd);
		device->BindResource(&res.dilated_depth, 2, cmd);
		device->BindUAV(&res.disocclusion_mask, 0, cmd);

		device->Dispatch(dispatchSrcX, dispatchSrcY, 1, cmd);
	}
	device->EventEnd(cmd);

	device->EventBegin("Create locks", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_LOCK_PASS], cmd);

		device->BindResource(&res.reactive_mask, 0, cmd);
		device->BindResource(&r_lock, 1, cmd);
		device->BindResource(&res.adjusted_color, 2, cmd);
		device->BindUAV(&rw_lock, 0, cmd);

		device->Dispatch(dispatchSrcX, dispatchSrcY, 1, cmd);
	}
	device->EventEnd(cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(&rw_lock),
			GPUBarrier::Image(&res.disocclusion_mask, ResourceState::UNORDERED_ACCESS, res.disocclusion_mask.desc.layout),
			GPUBarrier::Image(&rw_output, rw_output.desc.layout, ResourceState::UNORDERED_ACCESS),
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventBegin("Reproject and accumulate", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_ACCUMULATE_PASS], cmd);

		device->BindResource(&res.exposure, 0, cmd);
		device->BindResource(&res.dilated_motion, 2, cmd);
		device->BindResource(&r_output, 3, cmd);
		device->BindResource(&r_lock, 4, cmd);
		device->BindResource(&res.disocclusion_mask, 5, cmd);
		device->BindResource(&res.adjusted_color, 6, cmd);
		device->BindResource(&res.luminance_history, 7, cmd);
		device->BindResource(&res.lanczos_lut, 8, cmd);
		device->BindResource(&res.maximum_bias_lut, 9, cmd);
		device->BindResource(&res.dilated_reactive, 10, cmd);
		device->BindResource(&res.luminance_current, 11, cmd);
		device->BindUAV(&rw_output, 0, cmd);
		device->BindUAV(&rw_lock, 1, cmd);
#if !FFX_FSR2_OPTION_APPLY_SHARPENING
		device->BindUAV(&output, 2, cmd);
#endif // !FFX_FSR2_OPTION_APPLY_SHARPENING

		device->Dispatch(dispatchDstX, dispatchDstY, 1, cmd);
	}
	device->EventEnd(cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&rw_lock, ResourceState::UNORDERED_ACCESS, rw_lock.desc.layout),
			GPUBarrier::Image(&rw_output, ResourceState::UNORDERED_ACCESS, rw_output.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

#if FFX_FSR2_OPTION_APPLY_SHARPENING
	device->EventBegin("Sharpen (RCAS)", cmd);
	{
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_FSR2_RCAS_PASS], cmd);

		device->BindResource(&res.exposure, 0, cmd);
		device->BindResource(&rw_output, 1, cmd);
		device->BindUAV(&output, 0, cmd);

		device->BindDynamicConstantBuffer(rcasConsts, 1, cmd);

		const int32_t threadGroupWorkRegionDimRCAS = 16;
		const int32_t dispatchX = (fsr2_constants.displaySize[0] + (threadGroupWorkRegionDimRCAS - 1)) / threadGroupWorkRegionDimRCAS;
		const int32_t dispatchY = (fsr2_constants.displaySize[1] + (threadGroupWorkRegionDimRCAS - 1)) / threadGroupWorkRegionDimRCAS;

		device->Dispatch(dispatchX, dispatchY, 1, cmd);
	}
	device->EventEnd(cmd);
#endif // FFX_FSR2_OPTION_APPLY_SHARPENING

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Postprocess_Chromatic_Aberration(
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	float amount
)
{
	device->EventBegin("Postprocess_Chromatic_Aberration", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_CHROMATIC_ABERRATION], cmd);

	device->BindResource(&input, 0, cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = amount;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	device->EventEnd(cmd);
}
void Postprocess_Upsample_Bilateral(
	const Texture& input,
	const Texture& lineardepth,
	const Texture& output,
	CommandList cmd,
	bool pixelshader,
	float threshold
)
{
	device->EventBegin("Postprocess_Upsample_Bilateral", cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = threshold;
	postprocess.params0.w = float(input.desc.width) / float(output.desc.width);
	postprocess.params1.x = (float)input.desc.width;
	postprocess.params1.y = (float)input.desc.height;
	postprocess.params1.z = 1.0f / postprocess.params1.x;
	postprocess.params1.w = 1.0f / postprocess.params1.y;

	const int mip = (int)std::floor(std::max(1.0f, log2f(std::max((float)desc.width / (float)input.GetDesc().width, (float)desc.height / (float)input.GetDesc().height))));

	device->BindResource(&input, 0, cmd);
	device->BindResource(&lineardepth, 1, cmd);
	device->BindResource(&lineardepth, 2, cmd, std::min((int)lineardepth.desc.mip_levels - 1, mip));

	if (pixelshader)
	{
		device->BindPipelineState(&PSO_upsample_bilateral, cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->Draw(3, 0, cmd);
	}
	else
	{
		SHADERTYPE cs = CSTYPE_POSTPROCESS_UPSAMPLE_BILATERAL_FLOAT4;
		switch (desc.format)
		{
		case Format::R16_UNORM:
		case Format::R8_UNORM:
		case Format::R16_FLOAT:
		case Format::R32_FLOAT:
			cs = CSTYPE_POSTPROCESS_UPSAMPLE_BILATERAL_FLOAT1;
			break;
		case Format::R16G16B16A16_UNORM:
		case Format::R8G8B8A8_UNORM:
		case Format::B8G8R8A8_UNORM:
		case Format::R10G10B10A2_UNORM:
		case Format::R11G11B10_FLOAT:
		case Format::R16G16B16A16_FLOAT:
		case Format::R32G32B32A32_FLOAT:
			cs = CSTYPE_POSTPROCESS_UPSAMPLE_BILATERAL_FLOAT4;
			break;
		default:
			assert(0); // implement format!
			break;
		}
		device->BindComputeShader(&shaders[cs], cmd);
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		const GPUResource* uavs[] = {
			&output,
		};
		device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

		device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

		device->ClearUAV(&output, 0, cmd);
		device->Barrier(GPUBarrier::Memory(&output), cmd);

		device->Dispatch(
			(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
			1,
			cmd
		);

		device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	}

	device->EventEnd(cmd);
}
void Postprocess_Downsample4x(
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	bool hdrToSRGB
)
{
	device->EventBegin("Postprocess_Downsample4x", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_DOWNSAMPLE4X], cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = hdrToSRGB ? 1.0f : 0.0f;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->BindResource(&input, 0, cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	if (!gg_skip_output_clears) // GGMAX 3.185
		device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	device->EventEnd(cmd);
}
void Postprocess_Lineardepth(
	const Texture& input,
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("Postprocess_Lineardepth", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_LINEARDEPTH], cmd);

	const TextureDesc& desc = output.GetDesc();

	device->BindResource(&input, 0, cmd);

	device->BindUAV(&output, 0, cmd, 0);
	device->BindUAV(&output, 1, cmd, 1);
	device->BindUAV(&output, 2, cmd, 2);
	device->BindUAV(&output, 3, cmd, 3);
	device->BindUAV(&output, 4, cmd, 4);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(),
			GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventEnd(cmd);
}
void Postprocess_NormalsFromDepth(
	const Texture& depthbuffer,
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("Postprocess_NormalsFromDepth", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_NORMALSFROMDEPTH], cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.x = std::floor(std::max(1.0f, log2f(std::max((float)desc.width / (float)depthbuffer.GetDesc().width, (float)desc.height / (float)depthbuffer.GetDesc().height))));
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->BindResource(&depthbuffer, 0, cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Memory(),
			GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->EventEnd(cmd);
}
void Postprocess_Underwater(
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	bool gg_opaque_ceiling
)
{
	device->EventBegin("Postprocess_Underwater", cmd);
	auto range = wi::profiler::BeginRangeGPU("Underwater", cmd);

	device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_UNDERWATER], cmd);

	BindCommonResources(cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	// GGMAX 3.120: params0.x = the GG opaque-ceiling mode (underwaterCS); the struct is uninitialised, so both
	// params are set explicitly.
	postprocess.params0 = XMFLOAT4(gg_opaque_ceiling ? 1.0f : 0.0f, 0, 0, 0);
	postprocess.params1 = XMFLOAT4(0, 0, 0, 0);
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->BindResource(&input, 0, cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	if (!gg_skip_output_clears) // GGMAX 3.185
		device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}

static constexpr float meshblend_max_distance = 10.0f;
static constexpr float meshblend_stepsizes[] = { /*256,128,*/64,32,16,8,4,2,1 };
static constexpr int meshblend_final_read = arraysize(meshblend_stepsizes) % 2;
static constexpr int meshblend_final_write = 1 - meshblend_final_read;
void CreateMeshBlendResources(MeshBlendResources& res, XMUINT2 resolution)
{
	TextureDesc desc;
	desc.width = resolution.x;
	desc.height = resolution.y;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;

	desc.format = Format::R8G8_UNORM;
	device->CreateTexture(&desc, nullptr, &res.mask);
	device->SetName(&res.mask, "MeshBlend mask");

	desc.format = Format::R16G16_UINT;
	device->CreateTexture(&desc, nullptr, &res.expand[0]);
	device->SetName(&res.expand[0], "MeshBlend expand[0]");
	device->CreateTexture(&desc, nullptr, &res.expand[1]);
	device->SetName(&res.expand[1], "MeshBlend expand[1]");

	desc.format = Format::R11G11B10_FLOAT;
	device->CreateTexture(&desc, nullptr, &res.tmp, &res.expand[meshblend_final_write]); // aliased! Need to take into account the ping-ponging indices!
	device->SetName(&res.tmp, "MeshBlend temp");
}
void PostProcess_MeshBlend_EdgeProcess(
	const MeshBlendResources& res,
	CommandList cmd
)
{
	device->EventBegin("PostProcess_MeshBlend_EdgeProcess", cmd);
	auto range = wi::profiler::BeginRangeGPU("Mesh Blend - Edge procesing (Async compute)", cmd);

	BindCommonResources(cmd);

	const TextureDesc& desc = res.mask.GetDesc();

	PostProcess postprocess = {};
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.y = meshblend_max_distance;

	PushBarrier(GPUBarrier::Aliasing(&res.tmp , &res.expand[meshblend_final_write]));
	PushBarrier(GPUBarrier::Image(&res.mask, res.mask.desc.layout, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&res.expand[0], res.expand[0].desc.layout, ResourceState::UNORDERED_ACCESS));
	PushBarrier(GPUBarrier::Image(&res.expand[1], res.expand[1].desc.layout, ResourceState::UNORDERED_ACCESS));
	FlushBarriers(cmd);

	device->ClearUAV(&res.mask, 0, cmd);
	device->ClearUAV(&res.expand[0], 0, cmd);
	device->ClearUAV(&res.expand[1], 0, cmd);
	device->Barrier(GPUBarrier::Memory(&res.mask), cmd);
	device->Barrier(GPUBarrier::Memory(&res.expand[0]), cmd);
	device->Barrier(GPUBarrier::Memory(&res.expand[1]), cmd);

	// Create region map
	{
		device->EventBegin("Prepare", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MESH_BLEND_PREPARE], cmd);

		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindUAV(&res.mask, 0, cmd);
		device->BindUAV(&res.expand[0], 1, cmd);

		device->Dispatch(
			(desc.width + 7) / 8,
			(desc.height + 7) / 8,
			1,
			cmd
		);

		PushBarrier(GPUBarrier::Image(&res.mask, ResourceState::UNORDERED_ACCESS, res.mask.desc.layout));
		PushBarrier(GPUBarrier::Image(&res.expand[0], ResourceState::UNORDERED_ACCESS, res.expand[0].desc.layout));
		PushBarrier(GPUBarrier::Image(&res.expand[1], ResourceState::UNORDERED_ACCESS, res.expand[1].desc.layout));
		FlushBarriers(cmd);
		device->EventEnd(cmd);
	}

	// Expand edges by multipass jump flood
	int read = 0;
	int write = 1;
	{
		device->EventBegin("Expand", cmd);
		device->BindComputeShader(&shaders[CSTYPE_POSTPROCESS_MESH_BLEND_EXPAND], cmd);

		for (int i = 0; i < arraysize(meshblend_stepsizes); ++i)
		{
			device->Barrier(GPUBarrier::Image(&res.expand[write], res.expand[write].desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

			postprocess.params0.x = meshblend_stepsizes[i];
			device->PushConstants(&postprocess, sizeof(postprocess), cmd);

			device->BindResource(&res.expand[read], 0, cmd);
			device->BindResource(&res.mask, 1, cmd);
			device->BindUAV(&res.expand[write], 0, cmd);

			device->Dispatch(
				(desc.width + 7) / 8,
				(desc.height + 7) / 8,
				1,
				cmd
			);

			device->Barrier(GPUBarrier::Image(&res.expand[write], ResourceState::UNORDERED_ACCESS, res.expand[write].desc.layout), cmd);

			std::swap(read, write);
		}

		device->EventEnd(cmd);
	}

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void PostProcess_MeshBlend_Resolve(
	const MeshBlendResources& res,
	const Texture& output,
	const RenderPassImage* renderpass_images,
	uint32_t renderpass_image_count,
	CommandList cmd
)
{
	device->EventBegin("PostProcess_MeshBlend_Resolve", cmd);
	auto range = wi::profiler::BeginRangeGPU("Mesh Blend - Resolve (Gfx)", cmd);

	PushBarrier(GPUBarrier::Aliasing(&res.expand[meshblend_final_write], &res.tmp));
	PushBarrier(GPUBarrier::Image(&res.tmp, res.tmp.desc.layout, ResourceState::COPY_DST));
	PushBarrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::COPY_SRC));
	FlushBarriers(cmd);
	device->CopyResource(&res.tmp, &output, cmd);
	PushBarrier(GPUBarrier::Image(&res.tmp, ResourceState::COPY_DST, res.tmp.desc.layout));
	PushBarrier(GPUBarrier::Image(&output, ResourceState::COPY_SRC, output.desc.layout));
	FlushBarriers(cmd);

	BindCommonResources(cmd);

	const TextureDesc& desc = output.GetDesc();

	device->BindPipelineState(&PSO_mesh_blend_resolve, cmd);

	PostProcess postprocess = {};
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0.y = meshblend_max_distance;
	postprocess.params0.x = meshblend_stepsizes[0] * 4;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->BindResource(&res.tmp, 0, cmd);
	device->BindResource(&res.mask, 1, cmd);
	device->BindResource(&res.expand[meshblend_final_read], 2, cmd);

	device->RenderPassBegin(renderpass_images, renderpass_image_count, cmd);
	device->Draw(3, 0, cmd);
	device->RenderPassEnd(cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}
void Postprocess_Custom(
	const Shader& computeshader,
	const Texture& input,
	const Texture& output,
	CommandList cmd,
	const XMFLOAT4& params0,
	const XMFLOAT4& params1,
	const char* debug_name
)
{
	device->EventBegin(debug_name, cmd);
	auto range = wi::profiler::BeginRangeGPU(debug_name, cmd);

	device->BindComputeShader(&computeshader, cmd);

	BindCommonResources(cmd);

	const TextureDesc& desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = desc.width;
	postprocess.resolution.y = desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	postprocess.params0 = params0;
	postprocess.params1 = params1;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->BindResource(&input, 0, cmd);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->ClearUAV(&output, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->Dispatch(
		(desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	wi::profiler::EndRange(range);
	device->EventEnd(cmd);
}


void YUV_to_RGB(
	const Texture& input,
	int input_subresource_luminance,
	int input_subresource_chrominance,
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("YUV_to_RGB", cmd);

	device->BindComputeShader(&shaders[input.desc.array_size > 1 ? CSTYPE_YUV_TO_RGB_ARRAY : CSTYPE_YUV_TO_RGB], cmd);

	const TextureDesc& input_desc = input.GetDesc();
	const TextureDesc& output_desc = output.GetDesc();

	PostProcess postprocess;
	postprocess.resolution.x = input_desc.width;  // taking input desc resolution to avoid sampling padding texels
	postprocess.resolution.y = input_desc.height; // taking input desc resolution to avoid sampling padding texels
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->BindResource(&input, 0, cmd, input_subresource_luminance);
	device->BindResource(&input, 1, cmd, input_subresource_chrominance);

	const GPUResource* uavs[] = {
		&output,
	};
	device->BindUAVs(uavs, 0, arraysize(uavs), cmd);

	device->Barrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::UNORDERED_ACCESS), cmd);

	device->Dispatch(
		(output_desc.width + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		(output_desc.height + POSTPROCESS_BLOCKSIZE - 1) / POSTPROCESS_BLOCKSIZE,
		1,
		cmd
	);

	device->Barrier(GPUBarrier::Image(&output, ResourceState::UNORDERED_ACCESS, output.desc.layout), cmd);

	device->EventEnd(cmd);
}

void CopyDepthStencil(
	const Texture* input_depth,
	const Texture* input_stencil,
	const Texture& output_depth_stencil,
	CommandList cmd,
	uint8_t stencil_bits_to_copy,
	bool depthstencil_already_cleared
)
{
	device->EventBegin("CopyDepthStencil", cmd);

	bool manual_depthstencil_copy_required =
		(stencil_bits_to_copy != 0xFF) ||
		device->CheckCapability(GraphicsDeviceCapability::COPY_BETWEEN_DIFFERENT_IMAGE_ASPECTS_NOT_SUPPORTED)
	;

	if (manual_depthstencil_copy_required)
	{
		// Vulkan workaround:

		RenderPassImage rp[] = {
			RenderPassImage::DepthStencil(
				&output_depth_stencil,
				depthstencil_already_cleared ? RenderPassImage::LoadOp::LOAD : RenderPassImage::LoadOp::CLEAR
			),
		};
		device->RenderPassBegin(rp, arraysize(rp), cmd);

		Viewport vp;
		vp.width = (float)output_depth_stencil.desc.width;
		vp.height = (float)output_depth_stencil.desc.height;
		device->BindViewports(1, &vp, cmd);

		Rect rect;
		rect.left = 0;
		rect.right = output_depth_stencil.desc.width;
		rect.top = 0;
		rect.bottom = output_depth_stencil.desc.height;
		device->BindScissorRects(1, &rect, cmd);

		if (input_depth != nullptr)
		{
			device->EventBegin("CopyDepth", cmd);
			device->BindPipelineState(&PSO_copyDepth, cmd);
			PushBarrier(GPUBarrier::Image(input_depth, input_depth->desc.layout, ResourceState::SHADER_RESOURCE));
			device->BindResource(input_depth, 0, cmd);
			device->Draw(3, 0, cmd);
			PushBarrier(GPUBarrier::Image(input_depth, ResourceState::SHADER_RESOURCE, input_depth->desc.layout));
			device->EventEnd(cmd);
		}

		if (input_stencil != nullptr)
		{
			device->EventBegin("CopyStencilBits", cmd);
			PushBarrier(GPUBarrier::Image(input_stencil, input_stencil->desc.layout, ResourceState::SHADER_RESOURCE));
			device->BindResource(input_stencil, 0, cmd);

			StencilBitPush push = {};
			push.output_resolution_rcp.x = 1.0f / vp.width;
			push.output_resolution_rcp.y = 1.0f / vp.height;
			push.input_resolution = (input_stencil->desc.width & 0xFFFF) | (input_stencil->desc.height << 16u);

			uint32_t bit_index = 0;
			while (stencil_bits_to_copy != 0)
			{
				if (stencil_bits_to_copy & 0x1)
				{
					if (input_stencil->desc.sample_count > 1)
					{
						device->BindPipelineState(&PSO_copyStencilBit_MSAA[bit_index], cmd);
					}
					else
					{
						device->BindPipelineState(&PSO_copyStencilBit[bit_index], cmd);
					}
					push.bit = 1u << bit_index;
					device->PushConstants(&push, sizeof(push), cmd);
					device->BindStencilRef(push.bit, cmd);
					device->Draw(3, 0, cmd);
				}
				bit_index++;
				stencil_bits_to_copy >>= 1;
			}
			PushBarrier(GPUBarrier::Image(input_stencil, ResourceState::SHADER_RESOURCE, input_stencil->desc.layout));
			device->EventEnd(cmd);
		}

		device->RenderPassEnd(cmd);

	}
	else
	{
		// Normal copy from color to depth/stencil aspects:
		if (input_depth != nullptr)
		{
			PushBarrier(GPUBarrier::Image(input_depth, input_depth->desc.layout, ResourceState::COPY_SRC));
		}
		if (input_stencil != nullptr)
		{
			PushBarrier(GPUBarrier::Image(input_stencil, input_stencil->desc.layout, ResourceState::COPY_SRC));
		}
		PushBarrier(GPUBarrier::Image(&output_depth_stencil, output_depth_stencil.desc.layout, ResourceState::COPY_DST));
		FlushBarriers(cmd);

		if (input_depth != nullptr)
		{
			device->CopyTexture(
				&output_depth_stencil, 0, 0, 0, 0, 0,
				input_depth, 0, 0,
				cmd,
				nullptr,
				ImageAspect::DEPTH,
				ImageAspect::COLOR
			);
		}
		if (input_stencil != nullptr)
		{
			device->CopyTexture(
				&output_depth_stencil, 0, 0, 0, 0, 0,
				input_stencil, 0, 0,
				cmd,
				nullptr,
				ImageAspect::STENCIL,
				ImageAspect::COLOR
			);
		}

		if (input_depth != nullptr)
		{
			PushBarrier(GPUBarrier::Image(input_depth, ResourceState::COPY_SRC, input_depth->desc.layout));
		}
		if (input_stencil != nullptr)
		{
			PushBarrier(GPUBarrier::Image(input_stencil, ResourceState::COPY_SRC, input_stencil->desc.layout));
		}
		PushBarrier(GPUBarrier::Image(&output_depth_stencil, ResourceState::COPY_DST, output_depth_stencil.desc.layout));
		FlushBarriers(cmd);
	}

	device->EventEnd(cmd);
}

void ScaleStencilMask(
	const Viewport& vp,
	const Texture& input,
	CommandList cmd
)
{
	device->EventBegin("ScaleStencilMask", cmd);

	device->BindResource(&input, 0, cmd);

	RenderPassInfo info = device->GetRenderPassInfo(cmd);
	assert(IsFormatStencilSupport(info.ds_format)); // the current render pass must have stencil

	StencilBitPush push = {};
	push.output_resolution_rcp.x = 1.0f / vp.width;
	push.output_resolution_rcp.y = 1.0f / vp.height;
	push.input_resolution = (input.desc.width & 0xFFFF) | (input.desc.height << 16u);

	uint8_t stencil_bits_to_copy = 0xFF;
	uint32_t bit_index = 0;
	while (stencil_bits_to_copy != 0)
	{
		if (stencil_bits_to_copy & 0x1)
		{
			if (input.desc.sample_count > 1)
			{
				device->BindPipelineState(&PSO_copyStencilBit_MSAA[bit_index], cmd);
			}
			else
			{
				device->BindPipelineState(&PSO_copyStencilBit[bit_index], cmd);
			}
			push.bit = 1u << bit_index;
			device->PushConstants(&push, sizeof(push), cmd);
			device->BindStencilRef(push.bit, cmd);
			device->Draw(3, 0, cmd);
		}
		bit_index++;
		stencil_bits_to_copy >>= 1;
	}

	device->EventEnd(cmd);
}

void ExtractStencil(
	const Texture& input_depthstencil,
	const Texture& output,
	CommandList cmd
)
{
	device->EventBegin("ExtractStencil", cmd);

	if (device->CheckCapability(GraphicsDeviceCapability::COPY_BETWEEN_DIFFERENT_IMAGE_ASPECTS_NOT_SUPPORTED))
	{
		// Vulkan workaround:
		device->EventBegin("ExtractStencilBits", cmd);

		RenderPassImage rp[] = {
			RenderPassImage::RenderTarget(&output,RenderPassImage::LoadOp::CLEAR),
			RenderPassImage::DepthStencil(&input_depthstencil),
		};
		device->RenderPassBegin(rp, arraysize(rp), cmd);

		Viewport vp;
		vp.width = (float)output.desc.width;
		vp.height = (float)output.desc.height;
		device->BindViewports(1, &vp, cmd);

		Rect rect;
		rect.left = 0;
		rect.right = output.desc.width;
		rect.top = 0;
		rect.bottom = output.desc.height;
		device->BindScissorRects(1, &rect, cmd);

		StencilBitPush push = {};
		push.output_resolution_rcp.x = 1.0f / vp.width;
		push.output_resolution_rcp.y = 1.0f / vp.height;
		push.input_resolution = (input_depthstencil.desc.width & 0xFFFF) | (input_depthstencil.desc.height << 16u);

		device->BindStencilRef(0xFFFFFFFF, cmd);

		uint8_t stencil_bits_to_extract = 0xFF;
		uint32_t bit_index = 0;
		while (stencil_bits_to_extract != 0)
		{
			if (stencil_bits_to_extract & 0x1)
			{
				device->BindPipelineState(&PSO_extractStencilBit[bit_index], cmd);
				push.bit = 1u << bit_index;
				device->PushConstants(&push, sizeof(push), cmd);
				device->Draw(3, 0, cmd);
			}
			bit_index++;
			stencil_bits_to_extract >>= 1;
		}

		device->RenderPassEnd(cmd);

		device->EventEnd(cmd);
	}
	else
	{
		// Normal copy from stencil aspect to color:
		PushBarrier(GPUBarrier::Image(&input_depthstencil, input_depthstencil.desc.layout, ResourceState::COPY_SRC));
		PushBarrier(GPUBarrier::Image(&output, output.desc.layout, ResourceState::COPY_DST));
		FlushBarriers(cmd);

		device->CopyTexture(
			&output, 0, 0, 0, 0, 0,
			&input_depthstencil, 0, 0,
			cmd,
			nullptr,
			ImageAspect::COLOR,
			ImageAspect::STENCIL
		);

		PushBarrier(GPUBarrier::Image(&input_depthstencil, ResourceState::COPY_SRC, input_depthstencil.desc.layout));
		PushBarrier(GPUBarrier::Image(&output, ResourceState::COPY_DST, output.desc.layout));
		FlushBarriers(cmd);
	}

	device->EventEnd(cmd);
}

void ComputeReprojectedDepthPyramid(
	const Texture& input_depth,
	const Texture& input_velocity,
	const Texture& output_depth_pyramid,
	CommandList cmd
)
{
	device->EventBegin("ComputeReprojectedDepthPyramid", cmd);

	BindCommonResources(cmd);

	GPUResource empty;
	const GPUResource* unbind[] = {
		&empty,
		&empty,
		&empty,
		&empty,
	};

	device->BindComputeShader(&shaders[CSTYPE_DEPTH_REPROJECT], cmd);

	const TextureDesc& input_desc = input_depth.GetDesc();
	const TextureDesc& output_desc = output_depth_pyramid.GetDesc();

	PostProcess postprocess = {};
	postprocess.resolution.x = output_desc.width;
	postprocess.resolution.y = output_desc.height;
	postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
	postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	{
		GPUBarrier barriers[] = {
			GPUBarrier::Image(&output_depth_pyramid, output_depth_pyramid.desc.layout, ResourceState::UNORDERED_ACCESS),
		};
		device->Barrier(barriers, arraysize(barriers), cmd);
	}

	device->ClearUAV(&output_depth_pyramid, 0, cmd);
	device->Barrier(GPUBarrier::Memory(&output_depth_pyramid), cmd);

	device->BindResource(&input_depth, 0, cmd);
	device->BindResource(&input_velocity, 1, cmd);

	device->BindUAVs(unbind, 0, arraysize(unbind), cmd);

	device->BindUAV(&output_depth_pyramid, 0, cmd, 0);
	PushBarrier(GPUBarrier::Image(&output_depth_pyramid, ResourceState::UNORDERED_ACCESS, output_depth_pyramid.desc.layout, 0));

	if (output_desc.mip_levels > 1)
	{
		device->BindUAV(&output_depth_pyramid, 1, cmd, 1);
		PushBarrier(GPUBarrier::Image(&output_depth_pyramid, ResourceState::UNORDERED_ACCESS, output_depth_pyramid.desc.layout, 1));
	}

	device->Dispatch(
		(postprocess.resolution.x + 7 - 1) / 8,
		(postprocess.resolution.y + 7 - 1) / 8,
		1,
		cmd
	);

	FlushBarriers(cmd);

	device->BindComputeShader(&shaders[CSTYPE_DEPTH_PYRAMID], cmd);

	uint bottom = 2;
	while (output_desc.mip_levels > bottom)
	{
		device->BindUAVs(unbind, 0, arraysize(unbind), cmd);
		postprocess.resolution.x = std::max(1u, output_desc.width >> bottom);
		postprocess.resolution.y = std::max(1u, output_desc.height >> bottom);
		postprocess.resolution_rcp.x = 1.0f / postprocess.resolution.x;
		postprocess.resolution_rcp.y = 1.0f / postprocess.resolution.y;
		device->PushConstants(&postprocess, sizeof(postprocess), cmd);

		device->BindResource(&output_depth_pyramid, 0, cmd, bottom - 1);

		device->BindUAV(&output_depth_pyramid, 0, cmd, bottom);
		PushBarrier(GPUBarrier::Image(&output_depth_pyramid, ResourceState::UNORDERED_ACCESS, output_depth_pyramid.desc.layout, bottom));

		if (output_desc.mip_levels > (bottom + 1))
		{
			device->BindUAV(&output_depth_pyramid, 1, cmd, bottom + 1);
			PushBarrier(GPUBarrier::Image(&output_depth_pyramid, ResourceState::UNORDERED_ACCESS, output_depth_pyramid.desc.layout, bottom + 1));
		}

		device->Dispatch(
			(postprocess.resolution.x + 7 - 1) / 8,
			(postprocess.resolution.y + 7 - 1) / 8,
			1,
			cmd
		);

		FlushBarriers(cmd);

		bottom += 2;
	}

	device->EventEnd(cmd);
}

void DrawWaveEffect(const XMFLOAT4& color, CommandList cmd)
{
	device->EventBegin("DrawWaveEffect", cmd);

	BindCommonResources(cmd);

	device->BindPipelineState(&PSO_waveeffect, cmd);

	PostProcess postprocess = {};
	postprocess.params0 = color;
	device->PushConstants(&postprocess, sizeof(postprocess), cmd);

	device->Draw(3, 0, cmd);

	device->EventEnd(cmd);
}


Ray GetPickRay(long cursorX, long cursorY, const wi::Canvas& canvas, const CameraComponent& camera)
{
	float screenW = canvas.GetLogicalWidth();
	float screenH = canvas.GetLogicalHeight();

	XMMATRIX V = camera.GetView();
	XMMATRIX P = camera.GetProjection();
	XMMATRIX W = XMMatrixIdentity();
	XMVECTOR lineStart = XMVector3Unproject(XMVectorSet((float)cursorX, (float)cursorY, 1, 1), 0, 0, screenW, screenH, 0.0f, 1.0f, P, V, W);
	XMVECTOR lineEnd = XMVector3Unproject(XMVectorSet((float)cursorX, (float)cursorY, 0, 1), 0, 0, screenW, screenH, 0.0f, 1.0f, P, V, W);
	XMVECTOR rayDirection = XMVector3Normalize(XMVectorSubtract(lineEnd, lineStart));
	return Ray(lineStart, rayDirection);
}

void DrawBox(const wi::primitive::AABB& aabb, const XMFLOAT4& color, bool depth)
{
	DrawBox(aabb.getAsBoxMatrix(), color, depth);
}
void DrawBox(const XMMATRIX& boxMatrix, const XMFLOAT4& color, bool depth)
{
	XMFLOAT4X4 m;
	XMStoreFloat4x4(&m, boxMatrix);
	DrawBox(m, color, depth);
}
void DrawBox(const XMFLOAT4X4& boxMatrix, const XMFLOAT4& color, bool depth)
{
	if(depth)
		renderableBoxes_depth.push_back(std::make_pair(boxMatrix, color));
	else
		renderableBoxes.push_back(std::make_pair(boxMatrix,color));
}
void DrawBox(const BoundingOrientedBox& obb, const XMFLOAT4& color, bool depth)
{
	DrawBox(XMMatrixScalingFromVector(XMLoadFloat3(&obb.Extents)) * XMMatrixRotationQuaternion(XMLoadFloat4(&obb.Orientation)) * XMMatrixTranslationFromVector(XMLoadFloat3(&obb.Center)), color, depth);
}
void DrawSphere(const Sphere& sphere, const XMFLOAT4& color, bool depth)
{
	if(depth)
		renderableSpheres_depth.push_back(std::make_pair(sphere, color));
	else
		renderableSpheres.push_back(std::make_pair(sphere, color));
}
void DrawCapsule(const Capsule& capsule, const XMFLOAT4& color, bool depth)
{
	if(depth)
		renderableCapsules_depth.push_back(std::make_pair(capsule, color));
	else
		renderableCapsules.push_back(std::make_pair(capsule, color));
}
void DrawLine(const RenderableLine& line, bool depth)
{
	if(depth)
		renderableLines_depth.push_back(line);
	else
		renderableLines.push_back(line);
}
void DrawLine(const RenderableLine2D& line)
{
	renderableLines2D.push_back(line);
}
void DrawAxis(const XMMATRIX& matrix, float size, bool depth)
{
	RenderableLine line;

	// X
	line.start = XMFLOAT3(0, 0, 0);
	line.end = XMFLOAT3(size, 0, 0);
	line.color_start = line.color_end = XMFLOAT4(1, 0.2f, 0.2f, 1);
	XMStoreFloat3(&line.start, XMVector3Transform(XMLoadFloat3(&line.start), matrix));
	XMStoreFloat3(&line.end, XMVector3Transform(XMLoadFloat3(&line.end), matrix));
	DrawLine(line, depth);

	// Y
	line.start = XMFLOAT3(0, 0, 0);
	line.end = XMFLOAT3(0, size, 0);
	line.color_start = line.color_end = XMFLOAT4(0.2f, 1, 0.2f, 1);
	XMStoreFloat3(&line.start, XMVector3Transform(XMLoadFloat3(&line.start), matrix));
	XMStoreFloat3(&line.end, XMVector3Transform(XMLoadFloat3(&line.end), matrix));
	DrawLine(line, depth);

	// Z
	line.start = XMFLOAT3(0, 0, 0);
	line.end = XMFLOAT3(0, 0, size);
	line.color_start = line.color_end = XMFLOAT4(0.2f, 0.2f, 1, 1);
	XMStoreFloat3(&line.start, XMVector3Transform(XMLoadFloat3(&line.start), matrix));
	XMStoreFloat3(&line.end, XMVector3Transform(XMLoadFloat3(&line.end), matrix));
	DrawLine(line, depth);
}
void DrawPoint(const RenderablePoint& point, bool depth)
{
	if(depth)
		renderablePoints_depth.push_back(point);
	else
		renderablePoints.push_back(point);
}
void DrawTriangle(const RenderableTriangle& triangle, bool wireframe, bool depth)
{
	if(depth)
	{
		if (wireframe)
		{
			renderableTriangles_wireframe_depth.push_back(triangle);
		}
		else
		{
			renderableTriangles_solid_depth.push_back(triangle);
		}
	}
	else
	{
		if (wireframe)
		{
			renderableTriangles_wireframe.push_back(triangle);
		}
		else
		{
			renderableTriangles_solid.push_back(triangle);
		}
	}
}
void DrawDebugText(const char* text, const DebugTextParams& params)
{
	for (size_t i = 0; i < sizeof(DebugTextParams); ++i)
	{
		debugTextStorage.push_back(((uint8_t*)(&params))[i]);
	}
	size_t len = strlen(text) + 1;
	for (size_t i = 0; i < len; ++i)
	{
		debugTextStorage.push_back(uint8_t(text[i]));
	}
}
void DrawPaintRadius(const PaintRadius& paintrad)
{
	paintrads.push_back(paintrad);
}
void PaintIntoTexture(const PaintTextureParams& params)
{
	painttextures.push_back(params);
}
void PaintDecalIntoObjectSpaceTexture(const PaintDecalParams& params)
{
	paintdecals.push_back(params);
}
void DrawVoxelGrid(const wi::VoxelGrid* voxelgrid)
{
	renderableVoxelgrids.push_back(voxelgrid);
}
void DrawPathQuery(const wi::PathQuery* pathquery)
{
	renderablePathqueries.push_back(pathquery);
}
void DrawTrail(const wi::TrailRenderer* trail)
{
	renderableTrails.push_back(trail);
}

void AddDeferredMIPGen(const Texture& texture, bool preserve_coverage)
{
	deferredMIPGenLock.lock();
	deferredMIPGens.push_back(std::make_pair(texture, preserve_coverage));
	deferredMIPGenLock.unlock();
}
void AddDeferredBlockCompression(const wi::graphics::Texture& texture_src, const wi::graphics::Texture& texture_bc)
{
	deferredMIPGenLock.lock();
	deferredBCQueue.push_back(std::make_pair(texture_src, texture_bc));
	deferredMIPGenLock.unlock();
}



void SetWireframeMode(WIREFRAME_MODE mode) {
	wireframeMode = mode;
	wireRender = (mode != WIREFRAME_DISABLED);
}
bool IsWireRender() { return wireRender; }
WIREFRAME_MODE GetWireframeMode() { return wireframeMode; }
void SetToDrawDebugBoneLines(bool param) { debugBoneLines = param; }
bool GetToDrawDebugBoneLines() { return debugBoneLines; }
void SetToDrawDebugPartitionTree(bool param) { debugPartitionTree = param; }
bool GetToDrawDebugPartitionTree() { return debugPartitionTree; }
bool GetToDrawDebugEnvProbes() { return debugEnvProbes; }
void SetToDrawDebugEnvProbes(bool value) { debugEnvProbes = value; }
// GGMAX 2.75 (#155): see wiRenderer.h — game-set scale for the debug probe mirror spheres
float gg_debugprobe_sphere_scale = 1.0f;
void SetDebugEnvProbeSphereScale(float value) { gg_debugprobe_sphere_scale = value; }
// GGMAX 2.76 (#158): see wiRenderer.h — only the probe within gg_debugprobe_focus_radius of
// the focus point draws a mirror sphere (radius 0 = stock: every probe draws one)
float gg_debugprobe_focus_x = 0.0f;
float gg_debugprobe_focus_y = 0.0f;
float gg_debugprobe_focus_z = 0.0f;
float gg_debugprobe_focus_radius = 0.0f;
void SetDebugEnvProbeFocus(float x, float y, float z, float radius)
{
	gg_debugprobe_focus_x = x;
	gg_debugprobe_focus_y = y;
	gg_debugprobe_focus_z = z;
	gg_debugprobe_focus_radius = radius;
}
// GGMAX 2.89 (#157): PROBE INSPECTION MODE — see wiRenderer.h.
int gg_probeview_mode = 0;
float gg_probeview_mip = 0.0f;
void SetProbeView(int mode, float mip)
{
	gg_probeview_mode = mode;
	gg_probeview_mip = mip;
}
int GetProbeViewMode() { return gg_probeview_mode; }
void SetToDrawDebugEmitters(bool param) { debugEmitters = param; }
bool GetToDrawDebugEmitters() { return debugEmitters; }
void SetToDrawDebugForceFields(bool param) { debugForceFields = param; }
bool GetToDrawDebugForceFields() { return debugForceFields; }
void SetToDrawDebugCameras(bool param) { debugCameras = param; }
bool GetToDrawDebugCameras() { return debugCameras; }
void SetToDrawDebugColliders(bool param) { debugColliders = param; }
bool GetToDrawDebugColliders() { return debugColliders; }
void SetToDrawDebugSprings(bool param) { debugSprings = param; }
bool GetToDrawDebugSprings() { return debugSprings; }
bool GetToDrawGridHelper() { return gridHelper; }
void SetToDrawGridHelper(bool value) { gridHelper = value; }
bool GetToDrawVoxelHelper() { return VXGI_DEBUG; }
void SetToDrawVoxelHelper(bool value, int clipmap_level) { VXGI_DEBUG = value; VXGI_DEBUG_CLIPMAP = clipmap_level; }
void SetDebugLightCulling(bool enabled) { debugLightCulling = enabled; }
bool GetDebugLightCulling() { return debugLightCulling; }
void SetAdvancedLightCulling(bool enabled) { advancedLightCulling = enabled; }
bool GetAdvancedLightCulling() { return advancedLightCulling; }
void SetVariableRateShadingClassification(bool enabled) { variableRateShadingClassification = enabled; }
bool GetVariableRateShadingClassification() { return variableRateShadingClassification; }
void SetVariableRateShadingClassificationDebug(bool enabled) { variableRateShadingClassificationDebug = enabled; }
bool GetVariableRateShadingClassificationDebug() { return variableRateShadingClassificationDebug; }
void SetOcclusionCullingEnabled(bool value)
{
	occlusionCulling = value;
}
bool GetOcclusionCullingEnabled() { return occlusionCulling; }
void SetTemporalAAEnabled(bool enabled) { temporalAA = enabled; }
bool GetTemporalAAEnabled() { return temporalAA; }
void SetTemporalAADebugEnabled(bool enabled) { temporalAADEBUG = enabled; }
bool GetTemporalAADebugEnabled() { return temporalAADEBUG; }
void SetFreezeCullingCameraEnabled(bool enabled) { freezeCullingCamera = enabled; }
bool GetFreezeCullingCameraEnabled() { return freezeCullingCamera; }
void SetVXGIEnabled(bool enabled)
{
	VXGI_ENABLED = enabled;
}
bool GetVXGIEnabled() { return VXGI_ENABLED; }
void SetVXGIReflectionsEnabled(bool enabled) { VXGI_REFLECTIONS_ENABLED = enabled; }
bool GetVXGIReflectionsEnabled() { return VXGI_REFLECTIONS_ENABLED; }
void SetGameSpeed(float value) { GameSpeed = std::max(0.0f, value); }
float GetGameSpeed() { return GameSpeed; }
void SetShadowsEnabled(bool value)
{
	SHADOWS_ENABLED = value;
}
bool IsShadowsEnabled()
{
	return SHADOWS_ENABLED;
}
//GGMAX delayed shadow cascades
// GGMAX BR-0048 follow-up: will this frame's coming decision skip the far sun cascades? (the next decision's seq parity)
bool GG_DelayedShadowFarGroupWillSkip()
{
	if (!delayedShadowCascadesEnabled || !delayedShadowState.valid)
		return false;
	// review 2026-11-25 (2 of 2): only while decisions are RUNNING - one ran last frame. With Shadows Off (or the sun not
	// casting / static) no decision runs, seq freezes and the parity answer would hold every terrain LOD for good.
	GraphicsDevice* ggDev = wi::graphics::GetDevice();
	if (ggDev == nullptr || delayedShadowState.decisionFrame == ~0ull || ggDev->GetFrameCount() != delayedShadowState.decisionFrame + 1)
		return false;
	const int interval = delayedShadowCascadeInterval < 2 ? 2 : delayedShadowCascadeInterval;
	return ((delayedShadowState.seq + 1) % (uint64_t)interval) != 0;
}
// GGMAX 3.165 instrument: harness DELAYED_SHADOW_STATS [reset]
std::string GG_DelayedShadowStats(bool reset)
{
	char buf[2048];
	_snprintf(buf, sizeof(buf),
		"enabled=%d interval=%d | decisions %llu, forceAll %llu (!valid %llu, light %llu, dedicated %llu, RECT %llu, atlas %llu, LOCAL FULL CLEAR %llu) | "
		"no decision: disabled %llu, cascades>MAX %llu, cascades<=dedicated %llu, already decided %llu | DrawShadowmaps %llu, delayed path %llu (of them full clear %llu) | "
		"last changed sun rect %d,%d %dx%d (%llu changes) | localShadowCaching=%d | "
		"BR-0048 terrain: lod_hold=%d lod_held=%llu terrain_refresh=%llu | instrument: skip decisions %llu, STALE frames %llu (chunks %llu)",
		delayedShadowCascadesEnabled ? 1 : 0, delayedShadowCascadeInterval,
		(unsigned long long)gg_ds_decided.load(), (unsigned long long)gg_ds_forceall.load(),
		(unsigned long long)gg_ds_force_reason[0].load(), (unsigned long long)gg_ds_force_reason[1].load(), (unsigned long long)gg_ds_force_reason[2].load(),
		(unsigned long long)gg_ds_force_reason[3].load(), (unsigned long long)gg_ds_force_reason[4].load(), (unsigned long long)gg_ds_force_reason[5].load(),
		(unsigned long long)gg_ds_nodecide_reason[0].load(), (unsigned long long)gg_ds_nodecide_reason[1].load(),
		(unsigned long long)gg_ds_nodecide_reason[2].load(), (unsigned long long)gg_ds_nodecide_reason[3].load(),
		(unsigned long long)gg_ds_draw_calls.load(), (unsigned long long)gg_ds_draw_delayed.load(), (unsigned long long)gg_ds_draw_fullclear.load(),
		gg_ds_last_rect[0].load(), gg_ds_last_rect[1].load(), gg_ds_last_rect[2].load(), gg_ds_last_rect[3].load(),
		(unsigned long long)gg_ds_rect_changes.load(), localShadowCachingEnabled ? 1 : 0,
		gg_terrain_lod_hold ? 1 : 0, (unsigned long long)gg_terrain_lod_held.load(), (unsigned long long)gg_ds_terrain_refresh.load(),
		(unsigned long long)gg_ds_skip_frames.load(), (unsigned long long)gg_ds_stale_frames.load(), (unsigned long long)gg_ds_stale_chunks.load());
	buf[sizeof(buf) - 1] = 0;
	gg_ds_terrain_instrument = true; // GGMAX BR-0048 follow-up: the first read switches the stale counter on
	if (reset)
	{
		gg_ds_decided = 0; gg_ds_forceall = 0; gg_ds_staggered = 0; gg_ds_draw_calls = 0; gg_ds_draw_delayed = 0; gg_ds_draw_fullclear = 0;
		gg_ds_rect_changes = 0;
		gg_terrain_lod_held = 0; gg_ds_terrain_refresh = 0; gg_ds_skip_frames = 0; gg_ds_stale_frames = 0; gg_ds_stale_chunks = 0;
		for (auto& a : gg_ds_force_reason) a = 0;
		for (auto& a : gg_ds_nodecide_reason) a = 0;
	}
	return buf;
}
void SetDelayedShadowCascadesEnabled(bool value)
{
	delayedShadowCascadesEnabled = value;
	delayedShadowState.valid = false;
}
bool GetDelayedShadowCascadesEnabled()
{
	return delayedShadowCascadesEnabled;
}
void InvalidateDelayedShadowCascades()
{
	delayedShadowState.valid = false;
}
void SetDelayedShadowCascadeInterval(int frames)
{
	// far cascades (1..N) refresh every `frames`th frame together. 2 = default, 4 = "Laptop" mode.
	delayedShadowCascadeInterval = frames < 2 ? 2 : frames;
}
int GetDelayedShadowCascadeInterval()
{
	return delayedShadowCascadeInterval;
}
void SetRaytraceBounceCount(uint32_t bounces)
{
	raytraceBounceCount = bounces;
}
uint32_t GetRaytraceBounceCount()
{
	return raytraceBounceCount;
}
void SetRaytraceDebugBVHVisualizerEnabled(bool value)
{
	raytraceDebugVisualizer = value;
}
bool GetRaytraceDebugBVHVisualizerEnabled()
{
	return raytraceDebugVisualizer;
}
void SetRaytracedShadowsEnabled(bool value)
{
	raytracedShadows = value;
}
bool GetRaytracedShadowsEnabled()
{
	return raytracedShadows;
}
void SetTessellationEnabled(bool value)
{
	tessellationEnabled = value;
}
bool GetTessellationEnabled()
{
	return tessellationEnabled;
}
void SetDisableAlbedoMaps(bool value)
{
	disableAlbedoMaps = value;
}
bool IsDisableAlbedoMaps()
{
	return disableAlbedoMaps;
}
void SetForceDiffuseLighting(bool value)
{
	forceDiffuseLighting = value;
}
bool IsForceDiffuseLighting()
{
	return forceDiffuseLighting;
}
void SetDebugNormalVis(bool value)
{
	debugNormalVis = value;
}
bool IsDebugNormalVis()
{
	return debugNormalVis;
}
void SetScreenSpaceShadowsEnabled(bool value)
{
	SCREENSPACESHADOWS = value;
}
bool GetScreenSpaceShadowsEnabled()
{
	return SCREENSPACESHADOWS;
}
void SetSurfelGIEnabled(bool value)
{
	SURFELGI = value;
}
bool GetSurfelGIEnabled()
{
	return SURFELGI;
}
void SetSurfelGIDebugEnabled(SURFEL_DEBUG value)
{
	SURFELGI_DEBUG = value;
}
SURFEL_DEBUG GetSurfelGIDebugEnabled()
{
	return SURFELGI_DEBUG;
}
void SetDDGIEnabled(bool value)
{
	DDGI_ENABLED = value;
}
bool GetDDGIEnabled()
{
	return DDGI_ENABLED;
}
void SetDDGIDebugEnabled(bool value)
{
	DDGI_DEBUG_ENABLED = value;
}
bool GetDDGIDebugEnabled()
{
	return DDGI_DEBUG_ENABLED;
}
void SetDDGIRayCount(uint32_t value)
{
	DDGI_RAYCOUNT = value;
}
uint32_t GetDDGIRayCount()
{
	return DDGI_RAYCOUNT;
}
void SetDDGIBlendSpeed(float value)
{
	DDGI_BLEND_SPEED = value;
}
float GetDDGIBlendSpeed()
{
	return DDGI_BLEND_SPEED;
}
void SetGIBoost(float value)
{
	GI_BOOST = value;
}
float GetGIBoost()
{
	return GI_BOOST;
}
void SetMeshShaderAllowed(bool value)
{
	MESH_SHADER_ALLOWED = value;
}
bool IsMeshShaderAllowed()
{
	return MESH_SHADER_ALLOWED && device->CheckCapability(GraphicsDeviceCapability::MESH_SHADER);
}
void SetMeshletOcclusionCullingEnabled(bool value)
{
	MESHLET_OCCLUSION_CULLING = value;
}
bool IsMeshletOcclusionCullingEnabled()
{
	return MESHLET_OCCLUSION_CULLING;
}
void SetCapsuleShadowEnabled(bool value)
{
	CAPSULE_SHADOW_ENABLED = value;
}
bool IsCapsuleShadowEnabled()
{
	return CAPSULE_SHADOW_ENABLED;
}
void SetCapsuleShadowAngle(float value)
{
	CAPSULE_SHADOW_ANGLE = value;
}
float GetCapsuleShadowAngle()
{
	return CAPSULE_SHADOW_ANGLE;
}
void SetCapsuleShadowFade(float value)
{
	CAPSULE_SHADOW_FADE = value;
}
float GetCapsuleShadowFade()
{
	return CAPSULE_SHADOW_FADE;
}
void SetShadowLODOverrideEnabled(bool value)
{
	SHADOW_LOD_OVERRIDE = value;
}
bool IsShadowLODOverrideEnabled()
{
	return SHADOW_LOD_OVERRIDE;
}

wi::Resource CreatePaintableTexture(uint32_t width, uint32_t height, uint32_t mips, wi::Color initialColor)
{
	TextureDesc desc;
	desc.width = width;
	desc.height = height;
	desc.mip_levels = mips;
	if (desc.mip_levels == 0)
	{
		desc.mip_levels = GetMipCount(desc.width, desc.height);
	}
	desc.format = Format::R8G8B8A8_UNORM;
	desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS | BindFlag::RENDER_TARGET;
	desc.misc_flags = ResourceMiscFlag::TYPED_FORMAT_CASTING;
	wi::vector<wi::Color> data(desc.width * desc.height);
	std::fill(data.begin(), data.end(), initialColor);
	SubresourceData initdata[32] = {};
	for (uint32_t mip = 0; mip < desc.mip_levels; ++mip)
	{
		initdata[mip].data_ptr = data.data();
		initdata[mip].row_pitch = std::max(1u, desc.width >> mip) * GetFormatStride(desc.format);
	}
	Texture texture;
	GraphicsDevice* device = GetDevice();
	device->CreateTexture(&desc, initdata, &texture);

	static std::atomic<uint32_t> cnt = 0;
	device->SetName(&texture, std::string("PaintableTexture" + std::to_string(cnt.fetch_add(1u))).c_str());

	for (uint32_t i = 0; i < texture.GetDesc().mip_levels; ++i)
	{
		int subresource_index;
		subresource_index = device->CreateSubresource(&texture, SubresourceType::SRV, 0, 1, i, 1);
		assert(subresource_index == i);
		subresource_index = device->CreateSubresource(&texture, SubresourceType::UAV, 0, 1, i, 1);
		assert(subresource_index == i);
	}

	// This part must be AFTER mip level subresource creation:
	int srgb_subresource = -1;
	{
		Format srgb_format = GetFormatSRGB(desc.format);
		srgb_subresource = device->CreateSubresource(
			&texture,
			SubresourceType::SRV,
			0, -1,
			0, -1,
			&srgb_format
		);
	}

	wi::Resource resource;
	resource.SetTexture(texture, srgb_subresource);

	return resource;
}

}

// GGMAX 2026-08-05: global-scope bridge for the automation harness DUMP_OUTLINE command
// (avoids namespaced externs game-side). Returns the per-renderpass user-stencil draw
// counters defined above RenderMeshes.
namespace wi::renderer { extern std::atomic<uint64_t> gg_dbg_userstencil_draws[wi::enums::RENDERPASS_COUNT]; }
std::atomic<uint64_t>* GG_GetUserStencilDrawCounters(void)
{
	return wi::renderer::gg_dbg_userstencil_draws;
}
namespace wi::renderer { extern std::atomic<uint64_t> gg_dbg_total_draws[wi::enums::RENDERPASS_COUNT]; }
std::atomic<uint64_t>* GG_GetTotalDrawCounters(void)
{
	return wi::renderer::gg_dbg_total_draws;
}
