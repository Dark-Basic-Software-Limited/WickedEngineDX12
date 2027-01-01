#pragma once
#include "CommonInclude.h"
#include "wiEnums.h"
#include "wiGraphicsDevice.h"
#include "wiScene.h"
#include "wiECS.h"
#include "wiRectPacker.h"
#include "wiPrimitive.h"
#include "wiCanvas.h"
#include "wiMath.h"
#include "shaders/ShaderInterop_Renderer.h"
#include "shaders/ShaderInterop_SurfelGI.h"
#include "wiVector.h"
#include "wiSpinLock.h"
#include "wiAllocator.h"

#include <memory>
#include <limits>

namespace wi
{
	struct VoxelGrid;
	struct PathQuery;
	struct TrailRenderer;
}

namespace wi::renderer
{
	// GGMAX 3.29: discrete steps for distance-driven local shadow resolution. 0 = stock continuous
	// sizing, which re-renders every cached local shadow on every frame the camera translates.
	// Default 4. See the long note at the quantiser in wiRenderer.cpp's Shadowmap packing.
	extern int gg_shadow_res_steps;
	// GGMAX 3.30: 1 = a moving shadow caster refreshes only the lights it is actually near;
	// 0 = stock, where any moving caster re-renders every cached local shadow. See the note at
	// the Phase 2 decision in wiRenderer.cpp.
	extern int gg_shadow_perlight_invalidate;
	// GGMAX 3.30a: frames between forced round-robin refreshes of one cached local shadow. Bounds
	// how long ANY stale shadow can persist, including causes the moved-caster detector misses.
	// 0 disables. Default 4.
	extern int gg_shadow_refresh_floor;
	// GGMAX BR-0034: 1 = only local shadows whose own rect/pose changed re-render, and unchanged-size rects keep their
	// atlas place (sticky); cached lights render all faces. 0 = the old all-or-nothing layout invalidation.
	extern int gg_shadow_perlight_layout;
	// GGMAX BR-0034 part A: 1 = a cached local shadow whose light reaches no visible opaque pixel (main-view tiled light
	// culling feedback, unseen for gg_shadow_unseen_frames feedback frames) skips its re-renders until it is seen again.
	extern int gg_shadow_unseen_skip;
	extern int gg_shadow_unseen_frames;
	// GGMAX 3.31: 1 = draw every expensive material permutation (parallax occlusion mapping,
	// planar reflection, anisotropic, clearcoat, cloth, interior mapping) with the base PBR shader
	// and skip tessellation. UNLIT, WATER, CARTOON and TERRAINBLENDED are left alone - see the
	// note at the variant selection in wiRenderer.cpp.
	extern bool gg_depth_prepass; // GGMAX 3.185: the main prepass draws depth only, texture_depth comes from the depth buffer
	extern bool gg_wetmap_cull_objects; // GGMAX 3.185
	extern bool gg_delta_upload; // GGMAX 3.185
	extern bool gg_skip_output_clears; // GGMAX 3.185
	extern bool gg_gui_background_blur; // GGMAX 3.185
	extern std::atomic<uint64_t> gg_dbg_delta_bytes, gg_dbg_delta_total;
	extern int gg_super_quick_objects;
	// GGMAX 3.89: Water Reflection Size. Width in pixels of the planar reflection render
	// target. 0 = stock, which is GetInternalResolution() / 4 in each axis - 384x200 on a
	// 1536x801 window, confirmed with the harness DUMP_REFLECTION. >0 sets the WIDTH and the
	// height follows the internal resolution's aspect. Read at exactly one site,
	// RenderPath3D::setReflectionsEnabled, so every path that re-creates the reflection
	// targets picks it up for free - including ResizeBuffers and the game's own callers.
	extern int gg_reflection_width;
	// GGMAX 3.90: Water Reflection Blur. Number of 9-tap separable Gaussian passes run over
	// rtReflection_resolved after the planar reflection pass. 0 = off, image byte-identical.
	// The reflection is magnified ~4x on flat water, so one pass of ~2 texels sigma reads as
	// ~8 screen pixels of even diffusion. Substitutes for resolution: blur and supersampling
	// attack the same under-sampling.
	extern int gg_reflection_blur;
	constexpr wi::graphics::Format format_depthbuffer_main = wi::graphics::Format::D32_FLOAT_S8X24_UINT;
	constexpr wi::graphics::Format format_rendertarget_main = wi::graphics::Format::R11G11B10_FLOAT;
	constexpr wi::graphics::Format format_idbuffer = wi::graphics::Format::R32_UINT;
	constexpr wi::graphics::Format format_rendertarget_shadowmap = wi::graphics::Format::R16G16B16A16_FLOAT;
	// GGMAX 1.58: D32_FLOAT shadow depth (DX11-era fidelity; upstream shipped D16_UNORM).
	// The DX11 fork ran R32_TYPELESS/D32 shadow maps — D16 made every depth margin ~128x
	// coarser at the same bias numbers and quantized away the feathered soft-compare.
	//constexpr wi::graphics::Format format_depthbuffer_shadowmap = wi::graphics::Format::D16_UNORM;
	constexpr wi::graphics::Format format_depthbuffer_shadowmap = wi::graphics::Format::D32_FLOAT;
	constexpr wi::graphics::Format format_rendertarget_envprobe = wi::graphics::Format::R11G11B10_FLOAT;
	constexpr wi::graphics::Format format_depthbuffer_envprobe = wi::graphics::Format::D16_UNORM;

	// GGMAX 1.79: build object PSOs lazily (low-VRAM preset). Must be set BEFORE LoadShaders.
	// See the definition in wiRenderer.cpp for what it trades away.
	extern bool gg_pso_lazy_object;

	// GGMAX 2.08: hair/leaf DX11 parity — double-sided transparent geometry does not write depth.
	// Unlike gg_pso_lazy_object this is a SELECTION-time flag: both pipeline permutations are always
	// built, so it can be flipped live (harness SET_HAIRDEPTH) with no shader reload. See the
	// definition in wiRenderer.cpp for the full root cause.
	extern bool gg_transparent_doublesided_nodepthwrite;
	// Draws that took the parity path, cumulative. Proves the rule fired instead of assuming it.
	uint64_t GG_GetNoDepthWriteDrawCount();

	// GGMAX 2.09: first-person weapon depth carve (DX11 BLENDMODE_FORCEDEPTH). Same selection-time
	// nature as the flag above — live-toggleable via the harness SET_WEAPONDEPTH, no reload.
	extern int gg_weapon_front_first; // GGMAX 3.185
	extern bool gg_weapon_forcedepth;
	// GGMAX BR-0061: true = skip the first-person weapon set in every pass - the game mirrors its bHideWeapons
	// (Lua SetWeaponArmsVisible) here, as DX11 skipped SHADERTYPE_WEAPON.
	// BR-0061b: the set is GG_WEAPONSHADER (== DX11 shaderType WEAPON), not GG_FORCEDEPTH; see wiRenderer.cpp.
	extern bool gg_hide_weapons;
	// GGMAX BR-0061b: subsets skipped by gg_hide_weapons, cumulative (harness SET_WEAPONDEPTH readout).
	extern std::atomic<uint64_t> gg_dbg_hideweapon_skips;
	// GGMAX 2.10: DX11 product light falloff for punctual lights (energy*(1-d2/r2)^2, no 1/d2);
	// game passes intensity in DX11 energy units (30) when this is on. setup.ini `lightfalloff=0`.
	extern bool gg_dx11_light_falloff;
	// GGMAX 2026-12-09: true (default) = a wide spot's tile culling sphere is min(cone sphere, range sphere); false = stock cone
	// sphere (A/B only, harness SET_SPOTCULL).
	extern bool gg_spot_cull_tight;
	// GGMAX BR-0041: SDR tonemap output curve = DX11's pow(1/2.2) when true (default), stock sRGB when false.
	// The game sets it every frame from the level's "sRGB Output" tick box (visuals.SRGBOutput).
	extern bool gg_tonemap_gamma22;
	// GGMAX 3.114: DX11 fog curve (optical depth past fog start only). setup.ini `fogdx11curve=0`,
	// harness `SET_FOGCURVE 0|1` (fully live).
	extern bool gg_dx11_fog_curve;
	// GGMAX 3.126: MSAO blur/upsample depth tolerances behave as if the far plane were this many world
	// units whenever the camera's far plane is larger (0 = stock). setup.ini `msaoreffar`, harness
	// SET_MSAOREFFAR <units>. See Postprocess_MSAO.
	extern float gg_msao_reference_far;
	// GGMAX 3.126b: MSAO depth-pyramid pick at depth edges (0 stock top-left texel, 1 farthest, 2 nearest)
	// and the relative depth range that counts as an edge. setup.ini `msaodownsample`, harness SET_MSAODOWNSAMPLE.
	extern uint32_t gg_msao_downsample_mode;
	extern float gg_msao_downsample_edge;
	// GGMAX 3.129: forward light mask of env probe captures / voxelize (ForwardEntityCullingCPU). true (default) =
	// bit n names slot n of frameCB.lights, the type-sorted array the shader loads; false = stock (bit n =
	// position n in vis.visibleLights, which lights captures with the wrong lights). Harness SET_FWDLIGHTMASK, live.
	extern bool gg_forward_lightmask_slots;
	// GGMAX 3.129: harness DUMP_FWDLIGHTMASK audit. While on, every masked batch checks each set bit against the
	// slot table UpdatePerFrameData recorded this frame (0 by construction for the slots path; it measures the
	// stock mask). [0] = RENDERPASS_ENVMAPCAPTURE, [1] = RENDERPASS_VOXELIZE.
	extern bool gg_forward_lightmask_audit;
	struct GG_ForwardLightMaskAudit
	{
		uint64_t batches = 0;   // masks built
		uint64_t bits = 0;      // bits set
		uint64_t wrong = 0;     // set bits whose slot holds a light that does not touch the batch, or no light
		uint64_t missed = 0;    // lights in slots 0..63 that touch the batch but have no bit
		uint64_t overcap = 0;   // lights in slots 64+ that touch the batch (a 64-bit mask cannot name them)
	};
	void GG_GetForwardLightMaskAudit(GG_ForwardLightMaskAudit out[2], bool reset);
	// Scene light index stored in each frameCB.lights slot of the latest UpdatePerFrameData (first maxCount slots);
	// returns the frame's light slot count.
	uint32_t GG_GetForwardLightSlots(uint32_t* outLightIndices, uint32_t maxCount);
	// GGMAX 2.14: first-person weapon shadow-position pull (DX11 SHADERTYPE_WEAPON parity).
	// setup.ini `weaponshadow=0`, harness `SET_WEAPONSHADOW 0|1` (fully live).
	extern bool gg_weapon_shadow;
	// GGMAX 2.28: directional shadow-caster culling extrusion in WORLD UNITS (inches).
	// Stock Wicked's floor is a metres-scale 1000 units = 25 m, which culled casters whose
	// shadows were still on screen. 0 restores stock. Harness SET_SHADOWEXTRUDE <units>.
	// ⚠ Raising this pulls more casters into the NEAR cascades — measure before trusting it.
	extern float gg_shadow_caster_extrude;
	// GGMAX 2.28: per-frame count of objects the DIRECTIONAL cascade cull selected as casters.
	// The executed-check for gg_shadow_caster_extrude — VISIBLE_OBJECTS cannot see the effect,
	// so without this an A/B cannot distinguish "no cost" from "the knob did nothing".
	extern std::atomic<unsigned int> gg_dbg_shadow_casters;
	// GGMAX BR-0040: per-frame count of sun shadow draws that used the low-resolution slope bias (sun shadow 512/256/128).
	extern std::atomic<unsigned int> gg_dbg_sun_lowres_bias_draws;
	// GGMAX BR-0040: true (default) = the low-res sun slope bias above; false = stock bias at every resolution (A/B only).
	extern bool gg_sun_lowres_bias_enable;
	// GGMAX 2026-12-09: the sun's object-caster slope level, -1 = automatic (BR-0040), 0..3 = -4/-2/-1/-0.5 (testpro2 door leak), 4..5 = -8/-16 (BR-0063).
	extern int gg_sun_bias_level_override;
	// GGMAX 2026-12-09: GG's per-level Sun Shadow Bias as an engine level 0..5 (0 = slope -4 = DX11; 4..5 = -8 / -16, BR-0063 round 5), written every frame by GG.
	extern uint32_t gg_sun_bias_level_user;
	// GGMAX BR-0044: the same for point-light cube shadows below 256 (true = default; false = stock, A/B only).
	extern bool gg_point_lowres_bias_enable;
	// GGMAX 2026-12-09: SPOT / RECT shadow slope bias level, 0 = stock -4 (default), 1-3 = -2 / -1 / -0.5 (A/B, SET_SHADOW_RES spotbias).
	extern uint32_t gg_spot_shadow_bias_level;
	// GGMAX 2026-12-09: the slope level (default 3 = -0.5) for the opaque casters of a SPOT / RECT light with Double-Sided Shadows
	// ticked - closes the leak at a thin wall's base (A/B: SET_SHADOW_RES dsbias 0-3, 0 = stock).
	extern uint32_t gg_ds_shadow_bias_level;
	// GGMAX 2026-12-09: the level a GG light's "Spotlight Bias" = Default resolves to (3 = -0.5 = the Double-Sided tick's level;
	// BR-0068: written every frame by GG from the level's Spot Shadow Bias, 0..5;
	// harness SET_SHADOW_RES spotdefbias 0-3). Lights with their own level (LightComponent::SetShadowBiasLevel) ignore the tick's bias.
	extern uint32_t gg_spot_default_bias_level;
	// GGMAX BR-0063: GG character objects (ObjectComponent::IsGGCharacter) cast into SPOT / RECT shadow maps with DX11's -4 slope whatever the light's
	// Spotlight Bias (acne rings on a grazing-lit character otherwise). A/B: harness SET_SHADOW_RES charbias 0|1. Default true.
	extern bool gg_character_shadow_dx11_bias;
	// GGMAX 2026-12-09: SPOT shadow camera near plane (> 0 = GG units, < 0 = that fraction of the light range; 0.1 = stock/DX11).
	// The far plane is already the light range. A/B: harness SET_SHADOW_RES spotnear <value>. Default -0.01 (range / 100) since
	// 2026-12-09 for Lee's manual test; stock / DX11 = 0.1.
	extern float gg_spot_shadow_near;
	// GGMAX BR-0063 round 5 (Lee: wider acne controls per light type), written every frame by GG from per-level settings:
	// Spot Shadow Softness -> the cap on the range/100 near plane (0 = Default = gg_spot_shadow_near_cap 4; 0.1 = DX11), and
	// Point Shadow Bias -> every point light's slope level (-1 = Default = the BR-0044 resolution rule; 0..5). GG calls
	// InvalidateLocalShadows when either changes. Sun / spot levels 4..5 = slope -8 / -16 (STRONGER than stock -4).
	extern float gg_spot_shadow_near_cap_user;
	extern float gg_sun_shadow_feather; // GGMAX BR-0063 round 6: per-level Sun Shadow Softness, GG units (0 = Default)
	extern int gg_point_bias_level_user;
	extern float gg_point_shadow_cushion_scale; // GGMAX BR-0068: per-level Point Shadow Softness, x the 1.1% receiver cushion (1 = stock / DX11)
	// GGMAX 2026-12-09 (Lee: "I love the RIM idea"): a SPOT whose FULL cone is wider than this many degrees draws its shadow
	// into a light-aligned centre map (90 deg, on the light's axis) + 4 rim maps (the forward halves of the 4 side faces),
	// packed in one 3N x N strip, instead of ONE perspective map whose FOV = the cone. 0 = off = stock single map (DX11).
	// A/B: harness SET_SHADOW_RES spotrim <deg> / spotrimface <scale>.
	extern float gg_spot_rim_shadow_deg;
	// Centre face size N = spot setting x this x the distance downscale (default 0.577 = 1/sqrt(3): the 3N x N strip costs the
	// same atlas area as today's square map).
	extern float gg_spot_rim_face_scale;
	// GGMAX BR-0062: true (default) = SPOT / RECT / POINT shadow maps are drawn with depth clip ON (the DX11 fork's state);
	// false = depth clip off like the sun (pre-BR-0062, A/B only, harness SET_SHADOW_LOCALCLIP). The sun is never changed.
	extern bool gg_local_shadow_depthclip;
	// GGMAX BR-0062: CUMULATIVE local light shadow draws on the depth-clip twin / that fell back to depth clip off (instrument).
	extern std::atomic<unsigned int> gg_dbg_local_clip_draws;
	extern std::atomic<unsigned int> gg_dbg_local_clip_fallbacks;
	// GGMAX 2026-12-08 (DX11 parity): true (default) = SPOT shadow casters are culled to a sphere of 1.5x the light's range
	// as well as its frustum (DX11 fork); false = frustum only (pre-2026-12-08, A/B only, harness SET_SPOT_SHADOW_SPHERECULL).
	extern bool gg_spot_shadow_spherecull;
	// CUMULATIVE (instrument): spot shadow map passes rendered, casters queued into them, and frustum-passing casters the
	// range sphere rejected (counted in both A/B arms, so "would reject" is visible with the cull off too).
	extern std::atomic<unsigned int> gg_dbg_spot_shadow_passes;
	extern std::atomic<unsigned int> gg_dbg_spot_shadow_casters;
	extern std::atomic<unsigned int> gg_dbg_spot_shadow_sphererejects;
	// GGMAX 2026-12-08 (Lee): per-light Double-Sided Shadows (LightComponent::SetDoubleSidedShadow, GG light panel). true (default) =
	// honour the per-light flag; false = ignore it (A/B only, harness SET_LIGHT_DSSHADOW_ENABLE). CUMULATIVE counter: local light opaque
	// shadow passes drawn with every caster double-sided.
	extern bool gg_light_doublesided_shadows;
	extern std::atomic<unsigned int> gg_dbg_ds_shadow_passes;
	// GGMAX BR-0048: true (default) = terrain chunks cast SUN shadows at their drawn LOD even with SHADOW_LOD_OVERRIDE on;
	// false = the per-cascade override LOD like every other object (A/B only, harness SET_TERRAINSHADOWLOD).
	extern bool gg_terrain_shadow_view_lod;
	// GGMAX BR-0048 follow-up (Lee 2026-11-25: ONE frame of the old blotch at a distant LOD pop): with Delayed Shadows the
	// far sun cascades (1..N) refresh only every 2nd decision (4th on Laptop) and keep last frame's depth in between, so
	// a terrain chunk whose drawn LOD stepped on a skip frame was drawn against its OLD LOD's shadow for that frame.
	// true (default) = a shadow-casting terrain chunk's LOD step waits for the next far-cascade refresh (wiScene.cpp LOD
	// select; at most 1 frame on desktop), and a detail-mesh change (wiTerrain.cpp) refreshes the far cascades that frame.
	// false = before (A/B only, harness SET_TERRAINLODHOLD).
	extern bool gg_terrain_lod_hold;
	extern std::atomic<uint32_t> gg_terrain_caster_change;   // set by wiTerrain when a chunk's drawn detail mesh changes
	extern std::atomic<uint64_t> gg_terrain_lod_held;        // instrument: LOD steps held one frame (since reset)
	extern bool gg_ds_terrain_instrument;                    // harness: count stale terrain LODs on skip frames
	// true when this frame's coming Delayed Shadows decision will SKIP the far sun cascades (stagger parity only - a
	// forced refresh (camera move > 64 units, rect/atlas change) can still refresh them; holding then costs one frame of LOD).
	bool GG_DelayedShadowFarGroupWillSkip();
	// GGMAX (BR-0052 review): instrument - debug env-probe range boxes drawn / global-probe boxes skipped, last debug draw.
	extern uint32_t gg_dbg_probe_boxes_drawn;
	extern uint32_t gg_dbg_probe_boxes_global_skipped;
	// GGMAX 3.108: sun shadows of SHADOW_DISTANCE_FADE objects dissolve with their distance fade
	// (false = stock hard cut, for A/B); per-frame count of casters inside their fade band.
	extern bool gg_shadow_distance_fade;
	extern std::atomic<unsigned int> gg_dbg_shadow_fading;
	// GGMAX 2.31: per-MESH draw tracer for the harness WHYNOTDRAWN command. Set gg_dbg_watch_mesh
	// to a mesh index to arm it (-1 = off, zero cost). Counters are per RENDERPASS, so a mesh that
	// draws in SHADOW but not in MAIN — the "no mesh, perfect shadow" signature — is visible at a
	// glance. `nofilter` is the per-SUBSET material reject and `nopso` the silent missing-variant
	// skip; neither is observable from any per-object instrument.
	extern int gg_dbg_watch_mesh;
	// GGMAX 2.32: queue-build reject attribution for the watched mesh (DrawScene, per pass).
	// SEEN must equal the sum of the other seven — if it does not, distrust the tracer, not the bug.
	enum GG_QSTAGE { GG_Q_SEEN = 0, GG_Q_OCCLUDED, GG_Q_NOTRENDERABLE, GG_Q_FOREGROUND,
		GG_Q_NOTMAINCAM, GG_Q_NOREFLECT, GG_Q_FILTER, GG_Q_FADE, GG_Q_ADDED, GG_Q_COUNT };
	extern std::atomic<uint32_t> gg_dbg_watch_q[wi::enums::RENDERPASS_COUNT][GG_Q_COUNT];
	extern std::atomic<uint32_t> gg_dbg_watch_batches[wi::enums::RENDERPASS_COUNT];
	extern std::atomic<uint32_t> gg_dbg_watch_instances[wi::enums::RENDERPASS_COUNT];
	extern std::atomic<uint32_t> gg_dbg_watch_nobuffer[wi::enums::RENDERPASS_COUNT];
	extern std::atomic<uint32_t> gg_dbg_watch_subsets[wi::enums::RENDERPASS_COUNT];
	extern std::atomic<uint32_t> gg_dbg_watch_nofilter[wi::enums::RENDERPASS_COUNT];
	extern std::atomic<uint32_t> gg_dbg_watch_nopso[wi::enums::RENDERPASS_COUNT];
	extern std::atomic<uint32_t> gg_dbg_watch_draws[wi::enums::RENDERPASS_COUNT];
	uint64_t GG_GetForceDepthDrawCount();

	constexpr uint8_t raytracing_inclusion_mask_shadow = 1 << 0;
	constexpr uint8_t raytracing_inclusion_mask_reflection = 1 << 1;

	constexpr uint32_t CombineStencilrefs(wi::enums::STENCILREF engineStencilRef, uint8_t userStencilRef)
	{
		return (userStencilRef << 4) | static_cast<uint8_t>(engineStencilRef);
	}
	constexpr XMUINT2 GetEntityCullingTileCount(XMUINT2 internalResolution)
	{
		return XMUINT2(
			(internalResolution.x + TILED_CULLING_BLOCKSIZE - 1) / TILED_CULLING_BLOCKSIZE,
			(internalResolution.y + TILED_CULLING_BLOCKSIZE - 1) / TILED_CULLING_BLOCKSIZE
		);
	}
	constexpr XMUINT2 GetVisibilityTileCount(XMUINT2 internalResolution)
	{
		return XMUINT2(
			(internalResolution.x + VISIBILITY_BLOCKSIZE - 1) / VISIBILITY_BLOCKSIZE,
			(internalResolution.y + VISIBILITY_BLOCKSIZE - 1) / VISIBILITY_BLOCKSIZE
		);
	}

	const wi::graphics::Sampler* GetSampler(wi::enums::SAMPLERTYPES id);
	const wi::graphics::Shader* GetShader(wi::enums::SHADERTYPE id);
	const wi::graphics::InputLayout* GetInputLayout(wi::enums::ILTYPES id);
	const wi::graphics::RasterizerState* GetRasterizerState(wi::enums::RSTYPES id);
	const wi::graphics::DepthStencilState* GetDepthStencilState(wi::enums::DSSTYPES id);
	const wi::graphics::BlendState* GetBlendState(wi::enums::BSTYPES id);
	const wi::graphics::GPUBuffer* GetBuffer(wi::enums::BUFFERTYPES id);
	const wi::graphics::Texture* GetTexture(wi::enums::TEXTYPES id);

	// Returns a buffer preinitialized for quad index buffer laid out as:
	//	vertexID * 4 + [0, 1, 2, 2, 1, 3]
	//	Note: it will return 16-bit or 32-bit index buffer depending on max_quad_count
	const wi::graphics::GPUBuffer& GetIndexBufferForQuads(uint32_t max_quad_count);

	struct BufferSuballocation
	{
		wi::graphics::GPUBuffer alias;
		wi::allocator::PageAllocator::Allocation allocation;
		inline bool IsValid() const { return allocation.IsValid(); }
	};
	// Sub-allocate (thread-safe) from a global GPU buffer for memory aliasing purpose:
	//	The buffer will be DEFAULT usage, useable as vertex buffer, index buffer, shader resource and unordered access
	//	The purpose is to suballocate smaller GPUBuffers inside a larger GPUBuffer and bind the large GPUBuffer once as index buffer,
	//	while the small buffers can be allocated/deallocated from it with memory aliasing and also used regularly by themselves
	BufferSuballocation SuballocateGPUBuffer(uint64_t size);
	void UpdateGPUSuballocator(); // called every frame for deferred release of GPU suballocations
	// GGMAX 1.70 (VRAM census): mesh-data suballocator occupancy — blocks (256MB each), total and free bytes
	void GG_GetSuballocatorStats(unsigned int* out_blocks, unsigned long long* out_total_bytes, unsigned long long* out_free_bytes);

	void ModifyObjectSampler(const wi::graphics::SamplerDesc& desc);

	// Initializes the renderer
	void Initialize();

	// Clears the scene and the associated renderer resources
	void ClearWorld(wi::scene::Scene& scene);

	// Returns the shader binary directory
	const std::string& GetShaderPath();
	// Sets the shader binary directory
	void SetShaderPath(const std::string& path);
	// Returns the shader source directory
	const std::string& GetShaderSourcePath();
	// Sets the shader source directory
	void SetShaderSourcePath(const std::string& path);
	// Reload shaders
	void ReloadShaders();
	// Returns how many shaders are embedded (if wiShaderDump.h is used)
	//	wiShaderDump.h can be generated by OfflineShaderCompiler.exe using shaderdump argument
	size_t GetShaderDumpCount();
	size_t GetShaderErrorCount();
	size_t GetShaderMissingCount();

	bool LoadShader(
		wi::graphics::ShaderStage stage,
		wi::graphics::Shader& shader,
		const std::string& filename,
		wi::graphics::ShaderModel minshadermodel = wi::graphics::ShaderModel::SM_6_0,
		const wi::vector<std::string>& permutation_defines = {}
	);

	// Whether background pipeline compilations are active (returns number of active jobs)
	int IsPipelineCreationActive();

	struct Visibility
	{
		// User fills these:
		uint32_t layerMask = ~0u;
		const wi::scene::Scene* scene = nullptr;
		const wi::scene::CameraComponent* camera = nullptr;
		enum FLAGS
		{
			EMPTY = 0,
			ALLOW_OBJECTS = 1 << 0,
			ALLOW_LIGHTS = 1 << 1,
			ALLOW_DECALS = 1 << 2,
			ALLOW_ENVPROBES = 1 << 3,
			ALLOW_EMITTERS = 1 << 4,
			ALLOW_HAIRS = 1 << 5,
			ALLOW_COLLIDERS = 1 << 6,
			ALLOW_REQUEST_REFLECTION = 1 << 7,
			ALLOW_OCCLUSION_CULLING = 1 << 8,
			ALLOW_SHADOW_ATLAS_PACKING = 1 << 9,

			ALLOW_EVERYTHING = ~0u
		};
		uint32_t flags = EMPTY;
		bool gg_planar_reflection = false; // GGMAX 3.179: this is the planar reflection's view (camera = the mirrored camera, clip plane set)

		// wi::renderer::UpdateVisibility() fills these:
		wi::primitive::Frustum frustum;
		wi::vector<uint32_t> visibleObjects;
		wi::vector<uint32_t> visibleDecals;
		wi::vector<uint32_t> visibleEnvProbes;
		wi::vector<uint32_t> visibleEmitters;
		wi::vector<uint32_t> visibleHairs;
		wi::vector<uint32_t> visibleLights;
		wi::vector<wi::scene::ColliderComponent> visibleColliders;
		wi::rectpacker::State shadow_packer;
		wi::rectpacker::Rect rain_blocker_shadow_rect;
		wi::vector<wi::rectpacker::Rect> visibleLightShadowRects;

		std::atomic<uint32_t> object_counter;
		std::atomic<uint32_t> light_counter;

		wi::SpinLock locker;
		bool planar_reflection_visible = false;
		// GGMAX 3.179: who asked for the planar reflection (main view)
		bool gg_reflect_ocean = false;       // the ocean, not occluded
		bool gg_reflect_unbounded = false;   // an object whose use of the reflection has no known screen bounds (water shader, box at the eye)
		XMFLOAT4 gg_reflect_objects = XMFLOAT4(1, 1, -1, -1); // ndc x0 y0 x1 y1 around the asking objects; x0 > x1 = none
		float closestRefPlane = std::numeric_limits<float>::max();
		XMFLOAT4 reflectionPlane = XMFLOAT4(0, 1, 0, 0);
		std::atomic_bool volumetriclight_request{ false };
		std::atomic_bool transparents_visible{ false };
		std::atomic_bool mesh_blend_visible{ false };

		void Clear()
		{
			visibleObjects.clear();
			visibleLights.clear();
			visibleDecals.clear();
			visibleEnvProbes.clear();
			visibleEmitters.clear();
			visibleHairs.clear();
			visibleColliders.clear();

			object_counter.store(0);
			light_counter.store(0);

			closestRefPlane = std::numeric_limits<float>::max();
			planar_reflection_visible = false;
			gg_reflect_ocean = false;
			gg_reflect_unbounded = false;
			gg_reflect_objects = XMFLOAT4(1, 1, -1, -1);
			volumetriclight_request.store(false);
			transparents_visible.store(false);
			mesh_blend_visible.store(false);
		}

		bool IsRequestedPlanarReflections() const
		{
			return planar_reflection_visible;
		}
		bool IsRequestedVolumetricLights() const
		{
			return volumetriclight_request.load();
		}
		bool IsTransparentsVisible() const
		{
			return transparents_visible.load();
		}
		bool IsMeshBlendVisible() const
		{
			return mesh_blend_visible.load();
		}
	};

	// Performs frustum culling.
	void UpdateVisibility(Visibility& vis);
	// Prepares the scene for rendering
	void UpdatePerFrameData(
		wi::scene::Scene& scene,
		const Visibility& vis,
		FrameCB& frameCB,
		float dt
	);
	// Updates the GPU state according to the previously called UpdatePerFrameData()
	void UpdateRenderData(
		const Visibility& vis,
		const FrameCB& frameCB,
		wi::graphics::CommandList cmd
	);

	// Updates those GPU states that can be async
	void UpdateRenderDataAsync(
		const Visibility& vis,
		const FrameCB& frameCB,
		wi::graphics::CommandList cmd
	);

	// Copies the texture streaming requests from GPU to CPU
	void TextureStreamingReadbackCopy(
		const wi::scene::Scene& scene,
		wi::graphics::CommandList cmd
	);

	// Updates the ocean, can be on async compute
	void UpdateOcean(
		const Visibility& vis,
		wi::graphics::CommandList cmd
	);
	// Readback the ocean, can be on async compute or async copy
	void ReadbackOcean(
		const Visibility& vis,
		wi::graphics::CommandList cmd
	);

	void UpdateRaytracingAccelerationStructures(const wi::scene::Scene& scene, wi::graphics::CommandList cmd);

	// Binds all common constant buffers and samplers that may be used in all shaders
	void BindCommonResources(wi::graphics::CommandList cmd);
	// GGMAX 3.121: a per-command-list replacement for the frame constants. While set for cmd,
	// BindCommonResources(cmd) binds this buffer/offset at CBSLOT_RENDERER_FRAME instead of the shared
	// frame CB - so DrawScene, DrawSky, the tiled light culling and every other pass that re-binds the
	// frame constants on entry keep the caller's copy. Binding a copy once was not enough: DrawScene and
	// DrawSky call BindCommonResources first thing, so the 3.97 render-to-texture override never reached
	// a single draw. Thread-local and keyed on cmd: set and clear it on the thread that records cmd, and
	// clear it before that command list is finished. Set also binds it immediately.
	void GG_SetFrameCBOverride(wi::graphics::CommandList cmd, const wi::graphics::GPUBuffer& buffer, uint64_t offset);
	void GG_ClearFrameCBOverride(wi::graphics::CommandList cmd);
	// True while cmd has an override set (3.121: RenderMeshes skips Super Quick for such a list).
	bool GG_HasFrameCBOverride(wi::graphics::CommandList cmd);
	// Updates the per camera constant buffer need to call for each different camera that is used when calling DrawScene() and the like
	//	camera_previous : camera from previous frame, used for reprojection effects.
	//	camera_reflection : camera that renders planar reflection
	void BindCameraCB(
		const wi::scene::CameraComponent& camera,
		const wi::scene::CameraComponent& camera_previous,
		const wi::scene::CameraComponent& camera_reflection,
		wi::graphics::CommandList cmd
	);


	enum DRAWSCENE_FLAGS
	{
		DRAWSCENE_OPAQUE = 1 << 0, // include opaque objects
		DRAWSCENE_TRANSPARENT = 1 << 1, // include transparent objects
		DRAWSCENE_OCCLUSIONCULLING = 1 << 2, // enable skipping objects based on occlusion culling results
		DRAWSCENE_TESSELLATION = 1 << 3, // enable tessellation
		DRAWSCENE_HAIRPARTICLE = 1 << 4, // include hair particles
		DRAWSCENE_IMPOSTOR = 1 << 5, // include impostors
		DRAWSCENE_OCEAN = 1 << 6, // include ocean
		DRAWSCENE_SKIP_PLANAR_REFLECTION_OBJECTS = 1 << 7, // don't draw subsets which have planar reflection material
		DRAWSCENE_FOREGROUND_ONLY = 1 << 8, // only include objects that are tagged as foreground
		DRAWSCENE_MAINCAMERA = 1 << 9, // If this is active, then ObjectComponent with SetNotVisibleInMainCamera(true) won't be drawn
		DRAWSCENE_WIREFRAME_OVERLAY = 1 << 10, // draw wireframe overlay
		DRAWSCENE_GG_BELOW_WATER = 1 << 11, // GGMAX BR-0028 follow-up: skip objects whose AABB lies wholly above the weather's water height
		DRAWSCENE_GG_SECOND_CHANCE = 1 << 12, // GGMAX BR-0056: draw ONLY the occlusion-culled objects that have a query this frame, each predicated on it
	};

	// GGMAX BR-0056: may a second-chance pass run for this visibility this frame? (setting on, occlusion culling on and
	// allowed for vis, predication supported, culling camera not frozen, query heap valid). The caller also needs the
	// queries of THIS frame resolved into queryPredicationBuffer earlier on the same queue (RenderPath3D: merged list).
	bool GG_OcclusionSecondChanceActive(const Visibility& vis);

	// Draw the world from a camera. You must call BindCameraCB() at least once in this command list prior to this
	void DrawScene(
		const Visibility& vis,
		wi::enums::RENDERPASS renderPass,
		wi::graphics::CommandList cmd,
		uint32_t flags = DRAWSCENE_OPAQUE
	);

	// Process deferred requests such as AddDeferredMIPGen and AddDeferredBlockCompression:
	void ProcessDeferredTextureRequests(wi::graphics::CommandList cmd);

	// Compute volumetric cloud shadow data
	void ComputeVolumetricCloudShadows(
		wi::graphics::CommandList cmd,
		const wi::graphics::Texture* weatherMapFirst = nullptr,
		const wi::graphics::Texture* weatherMapSecond = nullptr
	);

	// Compute essential SkyAtmosphere textures for lighting, skyviewlut and cameravolume.
	void ComputeSkyAtmosphereTextures(wi::graphics::CommandList cmd);
	// Update SkyViewLut independently, used primarily for environtment probes.
	void ComputeSkyAtmosphereSkyViewLut(wi::graphics::CommandList cmd);
	// Update CameraVolumeLut independently, used primarily for environtment probes.
	void ComputeSkyAtmosphereCameraVolumeLut(wi::graphics::CommandList cmd);

	// Draw skydome centered to camera.
	void DrawSky(const wi::scene::Scene& scene, wi::graphics::CommandList cmd);
	// Draw shadow maps for each visible light that has associated shadow maps
	void DrawSun(wi::graphics::CommandList cmd);
	// Draw shadow maps for each visible light that has associated shadow maps
	void DrawShadowmaps(
		const Visibility& vis,
		wi::graphics::CommandList cmd
	);
	// Draw debug world. You must also enable what parts to draw, eg. SetToDrawGridHelper, etc, see implementation for details what can be enabled.
	void DrawDebugWorld(
		const wi::scene::Scene& scene,
		const wi::scene::CameraComponent& camera,
		const wi::Canvas& canvas,
		wi::graphics::CommandList cmd
	);
	// Draw wireframe overlay on top of scene geometry when wireframe mode is enabled
	void DrawWireframeOverlay(
		const Visibility& vis,
		wi::enums::RENDERPASS renderPass,
		wi::graphics::CommandList cmd
	);
	// Draw Soft offscreen particles.
	bool GG_AnyDistortion(const Visibility& vis); // GGMAX 3.185: would the distortion pass draw anything
	void DrawSoftParticles(
		const Visibility& vis,
		bool distortion, 
		wi::graphics::CommandList cmd
	);
	// GGMAX BR-0028: DX11 parity - WPE emitters sort BETWEEN transparent meshes (window, particle, window).
	// Open around the main-camera transparent DrawScene; RenderMeshes then draws every emitter farther than
	// the transparent batch it is about to draw, and DrawSoftParticles draws only the ones still left (the
	// nearest). gg_wpe_interleave = 0 restores the stock order (all emitters after all transparents).
	extern int gg_wpe_interleave;
	uint64_t GG_GetWPEInterleaveDrawCount();
	void GG_EmitterInterleaveBegin(const Visibility& vis, wi::graphics::CommandList cmd);
	void GG_EmitterInterleaveEnd(wi::graphics::CommandList cmd);
	// Draw the sprites and fonts from the scene
	void DrawSpritesAndFonts(
		const wi::scene::Scene& scene,
		const wi::scene::CameraComponent& camera,
		bool distortion,
		wi::graphics::CommandList cmd
	);
	// Draw simple light visualizer geometries
	//	instance_replication is used to render them into multiple texture slices
	void DrawLightVisualizers(
		const Visibility& vis,
		wi::graphics::CommandList cmd,
		uint32_t instance_replication = 1
	);
	// Draw volumetric light scattering effects
	void DrawVolumeLights(
		const Visibility& vis,
		wi::graphics::CommandList cmd
	);
	// Draw Lens Flares for lights that have them enabled
	void DrawLensFlares(
		const Visibility& vis,
		wi::graphics::CommandList cmd,
		const wi::graphics::Texture* texture_directional_occlusion = nullptr
	);
	// Call once per frame to re-render out of date environment probes
	void RefreshEnvProbes(const Visibility& vis, wi::graphics::CommandList cmd);
	// Call once per frame to re-render out of date impostors
	void RefreshImpostors(const wi::scene::Scene& scene, wi::graphics::CommandList cmd);
	// Call once per frame to render lightmaps
	void RefreshLightmaps(const wi::scene::Scene& scene, wi::graphics::CommandList cmd);
	// Call once per frame to render wetmaps
	void RefreshWetmaps(const Visibility& vis, wi::graphics::CommandList cmd);
	// Call once per frame to render PaintDecalIntoMeshSpaceTexture requests
	void PaintDecals(const wi::scene::Scene& scene, wi::graphics::CommandList cmd);

	// Run a compute shader that will resolve a MSAA depth buffer to a single-sample texture
	void ResolveMSAADepthBuffer(const wi::graphics::Texture& dst, const wi::graphics::Texture& src, wi::graphics::CommandList cmd);
	void DownsampleDepthBuffer(const wi::graphics::Texture& src, wi::graphics::CommandList cmd);

	struct TiledLightResources
	{
		XMUINT2 tileCount = {};
		wi::graphics::GPUBuffer entityTiles; // culled entity indices
	};
	void CreateTiledLightResources(TiledLightResources& res, XMUINT2 resolution);
	// Compute light grid tiles
	void ComputeTiledLightCulling(
		const TiledLightResources& res,
		const Visibility& vis,
		const wi::graphics::Texture& debugUAV,
		wi::graphics::CommandList cmd
	);

	struct LuminanceResources
	{
		wi::graphics::GPUBuffer luminance; // result luminance value
	};
	void CreateLuminanceResources(LuminanceResources& res, XMUINT2 resolution);
	void ComputeLuminance(
		const LuminanceResources& res,
		const wi::graphics::Texture& sourceImage,
		wi::graphics::CommandList cmd,
		float adaption_rate = 1,
		float eyeadaptionkey = 0.115f
	);

	struct BloomResources
	{
		wi::graphics::Texture texture_bloom;
		wi::graphics::Texture texture_temp;
	};
	void CreateBloomResources(BloomResources& res, XMUINT2 resolution);
	void ComputeBloom(
		const BloomResources& res,
		const wi::graphics::Texture& input,
		wi::graphics::CommandList cmd,
		float threshold = 1.0f, // cutoff value, pixels below this will not contribute to bloom
		float exposure = 1.0f,
		const wi::graphics::GPUBuffer* buffer_luminance = nullptr
	);

	void ComputeShadingRateClassification(
		const wi::graphics::Texture& output,
		const wi::graphics::Texture& debugUAV,
		wi::graphics::CommandList cmd
	);

	struct VisibilityResources
	{
		XMUINT2 tile_count = {};
		wi::graphics::GPUBuffer bins;
		wi::graphics::GPUBuffer binned_tiles;
		wi::graphics::Texture texture_payload_0;
		wi::graphics::Texture texture_payload_1;
		wi::graphics::Texture texture_normals;
		wi::graphics::Texture texture_roughness;

		// You can request any of these extra outputs to be written by VisibilityResolve:
		const wi::graphics::Texture* depthbuffer = nullptr; // depth buffer that matches with post projection
		const wi::graphics::Texture* lineardepth = nullptr; // depth buffer in linear space in [0,1] range
		const wi::graphics::Texture* primitiveID_resolved = nullptr; // resolved from MSAA texture_visibility input

		inline bool IsValid() const { return bins.IsValid(); }
	};
	// GGMAX: include_payload=false skips texture_payload_0/1 (32 B/pixel — ~39 MB at 1536x801).
	// The payloads are written/read ONLY by Visibility_Surface + Visibility_Shade, which run
	// solely under visibility_shading_in_compute; SSR & co. use Visibility_Surface_Reduced,
	// which needs just normals/roughness. Pass visibility_shading_in_compute here.
	void CreateVisibilityResources(VisibilityResources& res, XMUINT2 resolution, bool include_payload = true);
	void Visibility_Prepare(
		const VisibilityResources& res,
		const wi::graphics::Texture& input_primitiveID, // can be MSAA
		const wi::graphics::Texture& input_customDepth, // GGMAX 3.77: depth for ID-less draws
		wi::graphics::CommandList cmd,
		const wi::graphics::Texture* gg_input_depth = nullptr // GGMAX 3.185
	);
	void Visibility_Surface(
		const VisibilityResources& res,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);
	void Visibility_Surface_Reduced(
		const VisibilityResources& res,
		wi::graphics::CommandList cmd
	);
	void Visibility_Shade(
		const VisibilityResources& res,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);
	void Visibility_Velocity(
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);

	// Surfel GI: diffuse GI with ray tracing from surfels
	struct SurfelGIResources
	{
		wi::graphics::Texture result_halfres;
		wi::graphics::Texture result;
	};
	void CreateSurfelGIResources(SurfelGIResources& res, XMUINT2 resolution);
	void SurfelGI_Coverage(
		const SurfelGIResources& res,
		const wi::scene::Scene& scene,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& debugUAV,
		wi::graphics::CommandList cmd
	);
	void SurfelGI(
		const SurfelGIResources& res,
		const wi::scene::Scene& scene,
		wi::graphics::CommandList cmd
	);

	// DDGI: Dynamic Diffuse Global Illumination (probe-based ray tracing)
	void DDGI(
		const wi::scene::Scene& scene,
		wi::graphics::CommandList cmd
	);

	// VXGI: Voxel-based Global Illumination (voxel cone tracing-based)
	struct VXGIResources
	{
		wi::graphics::Texture diffuse;
		wi::graphics::Texture specular;
		mutable bool pre_clear = true;

		bool IsValid() const { return diffuse.IsValid(); }
	};
	void CreateVXGIResources(VXGIResources& res, XMUINT2 resolution);
	void VXGI_Voxelize(
		const Visibility& vis,
		wi::graphics::CommandList cmd
	);
	// Resolve VXGI to screen
	void VXGI_Resolve(
		const VXGIResources& res,
		const wi::scene::Scene& scene,
		wi::graphics::Texture texture_lineardepth,
		wi::graphics::CommandList cmd
	);

	void Postprocess_Blur_Gaussian(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& temp,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		int mip_src = -1,
		int mip_dst = -1,
		bool wide = false
	);
	void Postprocess_Blur_Bilateral(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& temp,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float depth_threshold = 1.0f,
		int mip_src = -1,
		int mip_dst = -1,
		bool wide = false
	);
	struct SSAOResources
	{
		wi::graphics::Texture temp;
	};
	void CreateSSAOResources(SSAOResources& res, XMUINT2 resolution);
	void Postprocess_SSAO(
		const SSAOResources& res,
		const wi::graphics::Texture& output,
		const wi::graphics::Texture& lineardepth,
		wi::graphics::CommandList cmd,
		float range = 1.0f,
		uint32_t samplecount = 16,
		float power = 1.0f
	);
	void Postprocess_HBAO(
		const SSAOResources& res,
		const wi::scene::CameraComponent& camera,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float power = 1.0f
		);
	struct MSAOResources
	{
		mutable bool cleared = false;
		wi::graphics::Texture texture_lineardepth_downsize1;
		wi::graphics::Texture texture_lineardepth_tiled1;
		wi::graphics::Texture texture_lineardepth_downsize2;
		wi::graphics::Texture texture_lineardepth_tiled2;
		wi::graphics::Texture texture_lineardepth_downsize3;
		wi::graphics::Texture texture_lineardepth_tiled3;
		wi::graphics::Texture texture_lineardepth_downsize4;
		wi::graphics::Texture texture_lineardepth_tiled4;
		wi::graphics::Texture texture_ao_merged1;
		wi::graphics::Texture texture_ao_hq1;
		wi::graphics::Texture texture_ao_smooth1;
		wi::graphics::Texture texture_ao_merged2;
		wi::graphics::Texture texture_ao_hq2;
		wi::graphics::Texture texture_ao_smooth2;
		wi::graphics::Texture texture_ao_merged3;
		wi::graphics::Texture texture_ao_hq3;
		wi::graphics::Texture texture_ao_smooth3;
		wi::graphics::Texture texture_ao_merged4;
		wi::graphics::Texture texture_ao_hq4;
	};
	void CreateMSAOResources(MSAOResources& res, XMUINT2 resolution);
	void Postprocess_MSAO(
		const MSAOResources& res,
		const wi::scene::CameraComponent& camera,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float power = 1.0f
		);
	struct RTAOResources
	{
		wi::graphics::Texture normals;
		wi::graphics::Texture denoised;

		mutable int frame = 0;
		wi::graphics::GPUBuffer tiles;
		wi::graphics::GPUBuffer metadata;
		wi::graphics::Texture scratch[2];
		wi::graphics::Texture moments[2];
	};
	void CreateRTAOResources(RTAOResources& res, XMUINT2 resolution);
	void Postprocess_RTAO(
		const RTAOResources& res,
		const wi::scene::Scene& scene,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float range = 1.0f,
		float power = 1.0f
	);
	struct RTDiffuseResources
	{
		mutable int frame = 0;
		wi::graphics::Texture texture_rayIndirectDiffuse;
		wi::graphics::Texture texture_spatial;
		wi::graphics::Texture texture_spatial_variance;
		wi::graphics::Texture texture_temporal[2];
		wi::graphics::Texture texture_temporal_variance[2];
	};
	void CreateRTDiffuseResources(RTDiffuseResources& res, XMUINT2 resolution);
	void Postprocess_RTDiffuse(
		const RTDiffuseResources& res,
		const wi::scene::Scene& scene,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float range = 1000.0f
	);
	struct SSGIResources
	{
		mutable bool cleared = false;
		wi::graphics::Texture texture_atlas_depth;
		wi::graphics::Texture texture_atlas_color;
		wi::graphics::Texture texture_depth_mips;
		wi::graphics::Texture texture_normal_mips;
		wi::graphics::Texture texture_diffuse_mips;
	};
	void CreateSSGIResources(SSGIResources& res, XMUINT2 resolution);
	void Postprocess_SSGI(
		const SSGIResources& res,
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& input_depth,
		const wi::graphics::Texture& input_normal,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float depthRejection = 8
	);
	struct RTReflectionResources
	{
		mutable int frame = 0;
		wi::graphics::Texture texture_rayIndirectSpecular;
		wi::graphics::Texture texture_rayDirectionPDF;
		wi::graphics::Texture texture_rayLengths;
		wi::graphics::Texture texture_resolve;
		wi::graphics::Texture texture_resolve_variance;
		wi::graphics::Texture texture_resolve_reprojectionDepth;
		wi::graphics::Texture texture_temporal[2];
		wi::graphics::Texture texture_temporal_variance[2];
	};
	void CreateRTReflectionResources(RTReflectionResources& res, XMUINT2 resolution);
	void Postprocess_RTReflection(
		const RTReflectionResources& res,
		const wi::scene::Scene& scene,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float range = 1000.0f,
		float roughnessCutoff = 0.5f
	);
	struct SSRResources
	{
		mutable int frame = 0;
		wi::graphics::Texture texture_tile_minmax_roughness_horizontal;
		wi::graphics::Texture texture_tile_minmax_roughness;
		wi::graphics::Texture texture_depth_hierarchy;
		wi::graphics::Texture texture_rayIndirectSpecular;
		wi::graphics::Texture texture_rayDirectionPDF;
		wi::graphics::Texture texture_rayLengths;
		wi::graphics::Texture texture_resolve;
		wi::graphics::Texture texture_resolve_variance;
		wi::graphics::Texture texture_resolve_reprojectionDepth;
		wi::graphics::Texture texture_temporal[2];
		wi::graphics::Texture texture_temporal_variance[2];
		wi::graphics::GPUBuffer buffer_tile_tracing_statistics;
		wi::graphics::GPUBuffer buffer_tiles_tracing_earlyexit;
		wi::graphics::GPUBuffer buffer_tiles_tracing_cheap;
		wi::graphics::GPUBuffer buffer_tiles_tracing_expensive;
	};
	void CreateSSRResources(SSRResources& res, XMUINT2 resolution);
	void Postprocess_SSR(
		const SSRResources& res,
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float roughnessCutoff = 0.6f
	);
	struct RTShadowResources
	{
		wi::graphics::Texture raytraced;
		wi::graphics::Texture temporal[2];
		wi::graphics::Texture normals;

		mutable int frame = 0;
		wi::graphics::GPUBuffer tiles;
		wi::graphics::GPUBuffer metadata;
		wi::graphics::Texture scratch[4][2];
		wi::graphics::Texture moments[4][2];
		wi::graphics::Texture denoised;
	};
	void CreateRTShadowResources(RTShadowResources& res, XMUINT2 resolution);
	void Postprocess_RTShadow(
		const RTShadowResources& res,
		const wi::scene::Scene& scene,
		const wi::graphics::GPUBuffer& entityTiles_Opaque,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);
	struct ScreenSpaceShadowResources
	{
		wi::graphics::Texture lowres;
	};
	void CreateScreenSpaceShadowResources(ScreenSpaceShadowResources& res, XMUINT2 resolution);
	void Postprocess_ScreenSpaceShadow(
		const ScreenSpaceShadowResources& res,
		const wi::graphics::GPUBuffer& entityTiles_Opaque,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float range = 1,
		uint32_t samplecount = 16
	);
	void Postprocess_LightShafts(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		const XMFLOAT2& center,
		float strength = 0.1f
	);
	struct DepthOfFieldResources
	{
		wi::graphics::Texture texture_tilemax_horizontal;
		wi::graphics::Texture texture_tilemin_horizontal;
		wi::graphics::Texture texture_tilemax;
		wi::graphics::Texture texture_tilemin;
		wi::graphics::Texture texture_neighborhoodmax;
		wi::graphics::Texture texture_presort;
		wi::graphics::Texture texture_prefilter;
		wi::graphics::Texture texture_main;
		wi::graphics::Texture texture_postfilter;
		wi::graphics::Texture texture_alpha1;
		wi::graphics::Texture texture_alpha2;
		wi::graphics::GPUBuffer buffer_tile_statistics;
		wi::graphics::GPUBuffer buffer_tiles_earlyexit;
		wi::graphics::GPUBuffer buffer_tiles_cheap;
		wi::graphics::GPUBuffer buffer_tiles_expensive;

		bool IsValid() const { return texture_tilemax_horizontal.IsValid(); }
	};
	void CreateDepthOfFieldResources(DepthOfFieldResources& res, XMUINT2 resolution);
	void Postprocess_DepthOfField(
		const DepthOfFieldResources& res,
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float coc_scale = 10,
		float max_coc = 18
	);
	void Postprocess_Outline(
		const wi::graphics::Texture& input,
		wi::graphics::CommandList cmd,
		float threshold = 0.1f,
		float thickness = 1.0f,
		const XMFLOAT4& color = XMFLOAT4(0, 0, 0, 1)
	);
	struct MotionBlurResources
	{
		wi::graphics::Texture texture_tilemin_horizontal;
		wi::graphics::Texture texture_tilemax_horizontal;
		wi::graphics::Texture texture_tilemax;
		wi::graphics::Texture texture_tilemin;
		wi::graphics::Texture texture_neighborhoodmax;
		wi::graphics::GPUBuffer buffer_tile_statistics;
		wi::graphics::GPUBuffer buffer_tiles_earlyexit;
		wi::graphics::GPUBuffer buffer_tiles_cheap;
		wi::graphics::GPUBuffer buffer_tiles_expensive;

		bool IsValid() const { return texture_tilemax_horizontal.IsValid(); }
	};
	void CreateMotionBlurResources(MotionBlurResources& res, XMUINT2 resolution);
	void Postprocess_MotionBlur(
		float dt, // delta time in seconds
		const MotionBlurResources& res,
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float strength = 100.0f
	);
	struct AerialPerspectiveResources
	{
		wi::graphics::Texture texture_output;
	};
	void CreateAerialPerspectiveResources(AerialPerspectiveResources& res, XMUINT2 resolution);
	void Postprocess_AerialPerspective(
		const AerialPerspectiveResources& res,
		wi::graphics::CommandList cmd
	);
	struct VolumetricCloudResources
	{
		mutable int frame = -1;
		XMUINT2 final_resolution = {};
		wi::graphics::Texture texture_cloudRender;
		wi::graphics::Texture texture_cloudDepth;
		wi::graphics::Texture texture_reproject[2];
		wi::graphics::Texture texture_reproject_depth[2];
		wi::graphics::Texture texture_reproject_additional[2];
		wi::graphics::Texture texture_cloudMask;

		void ResetFrame() const { frame = -1; }
		void AdvanceFrame() const { frame++; }
		int GetTemporalOutputIndex() const { return frame % 2; }
		int GetTemporalInputIndex() const { return 1 - GetTemporalOutputIndex(); }
	};
	void CreateVolumetricCloudResources(VolumetricCloudResources& res, XMUINT2 resolution);
	void Postprocess_VolumetricClouds(
		const VolumetricCloudResources& res,
		wi::graphics::CommandList cmd,
		const wi::scene::CameraComponent& camera,
		const wi::scene::CameraComponent& camera_previous,
		const wi::scene::CameraComponent& camera_reflection,
		const bool jitterEnabled,
		const wi::graphics::Texture* weatherMapFirst = nullptr,
		const wi::graphics::Texture* weatherMapSecond = nullptr
	);
	void Postprocess_VolumetricClouds_Upsample(
		const VolumetricCloudResources& res,
		wi::graphics::CommandList cmd
	);
	void Postprocess_FXAA(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);
	struct TemporalAAResources
	{
		mutable int frame = 0;
		wi::graphics::Texture texture_temporal[2];

		bool IsValid() const { return texture_temporal[0].IsValid(); }
		const wi::graphics::Texture* GetCurrent() const { return &texture_temporal[frame % arraysize(texture_temporal)]; }
		const wi::graphics::Texture* GetHistory() const { return &texture_temporal[(frame + 1) % arraysize(texture_temporal)]; }
	};
	void CreateTemporalAAResources(TemporalAAResources& res, XMUINT2 resolution);
	void Postprocess_TemporalAA(
		const TemporalAAResources& res,
		const wi::graphics::Texture& input,
		wi::graphics::CommandList cmd
	);
	void Postprocess_Sharpen(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float amount = 1.0f
	);
	void Postprocess_CRT(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float flicker_amount = 0,
		float flicker_timer = 0,
		bool srgb = true // if true, then srgb->linear->crt filter->srgb conversion will be done
	);
	enum class Tonemap
	{
		Reinhard,
		ACES
	};
	void Postprocess_Tonemap(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float exposure,
		float brightness,
		float contrast,
		float saturation,
		bool dither,
		const wi::graphics::Texture* texture_colorgradinglut = nullptr,
		const wi::graphics::Texture* texture_distortion = nullptr,
		const wi::graphics::GPUBuffer* buffer_luminance = nullptr,
		const wi::graphics::Texture* texture_bloom = nullptr,
		wi::graphics::ColorSpace display_colorspace = wi::graphics::ColorSpace::SRGB,
		Tonemap tonemap = Tonemap::Reinhard,
		const wi::graphics::Texture* texture_distortion_overlay = nullptr,
		float hdr_calibration = 1
	);
	void Postprocess_FSR(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& temp,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float sharpness = 1.0f
	);
	struct FSR2Resources
	{
		struct Fsr2Constants
		{
			int32_t   renderSize[2];
			int32_t   displaySize[2];
			uint32_t  lumaMipDimensions[2];
			uint32_t  lumaMipLevelToUse;
			uint32_t  frameIndex;
			float     displaySizeRcp[2];
			float     jitterOffset[2];
			float     deviceToViewDepth[4];
			float     depthClipUVScale[2];
			float     postLockStatusUVScale[2];
			float     reactiveMaskDimRcp[2];
			float     motionVectorScale[2];
			float     downscaleFactor[2];
			float     preExposure;
			float     tanHalfFOV;
			float     motionVectorJitterCancellation[2];
			float     jitterPhaseCount;
			float     lockInitialLifetime;
			float     lockTickDelta;
			float     deltaTime;
			float     dynamicResChangeFactor;
			float     lumaMipRcp;
		};
		mutable Fsr2Constants fsr2_constants = {};
		wi::graphics::Texture adjusted_color;
		wi::graphics::Texture luminance_current;
		wi::graphics::Texture luminance_history;
		wi::graphics::Texture exposure;
		wi::graphics::Texture previous_depth;
		wi::graphics::Texture dilated_depth;
		wi::graphics::Texture dilated_motion;
		wi::graphics::Texture dilated_reactive;
		wi::graphics::Texture disocclusion_mask;
		wi::graphics::Texture lock_status[2];
		wi::graphics::Texture reactive_mask;
		wi::graphics::Texture lanczos_lut;
		wi::graphics::Texture maximum_bias_lut;
		wi::graphics::Texture spd_global_atomic;
		wi::graphics::Texture output_internal[2];

		bool IsValid() const { return adjusted_color.IsValid(); }

		XMFLOAT2 GetJitter() const;
	};
	void CreateFSR2Resources(FSR2Resources& res, XMUINT2 render_resolution, XMUINT2 presentation_resolution);
	void Postprocess_FSR2(
		const FSR2Resources& res,
		const wi::scene::CameraComponent& camera,
		const wi::graphics::Texture& input_pre_alpha,
		const wi::graphics::Texture& input_post_alpha,
		const wi::graphics::Texture& input_depth,
		const wi::graphics::Texture& input_velocity,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float dt, // delta time in seconds
		float sharpness = 0.5f
	);
	void Postprocess_Chromatic_Aberration(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		float amount = 1.0f
	);
	void Postprocess_Upsample_Bilateral(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& lineardepth,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		bool is_pixelshader = false,
		float threshold = 1.0f
	);
	void Postprocess_Downsample4x(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		bool hdrToSRGB = false
	);
	void Postprocess_Lineardepth(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);
	void Postprocess_NormalsFromDepth(
		const wi::graphics::Texture& depthbuffer,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);
	void Postprocess_Underwater(
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		bool gg_opaque_ceiling = false   // GGMAX 3.120: GG stand-in ceiling fogs by the plane distance
	);
	struct MeshBlendResources
	{
		wi::graphics::Texture mask;
		wi::graphics::Texture tmp;
		wi::graphics::Texture expand[2];

		bool IsValid() const { return mask.IsValid(); }
	};
	void CreateMeshBlendResources(MeshBlendResources& res, XMUINT2 resolution);
	void PostProcess_MeshBlend_EdgeProcess( // this part can be run on async compute, it doesn't need color buffer, only the primID
		const MeshBlendResources& res,
		wi::graphics::CommandList cmd
	);
	void PostProcess_MeshBlend_Resolve( // this part can only be run on gfx queue, it will use renderpass internally (to support MSAA)
		const MeshBlendResources& res,
		const wi::graphics::Texture& output,
		const wi::graphics::RenderPassImage* renderpass_images,
		uint32_t renderpass_image_count,
		wi::graphics::CommandList cmd
	);
	void Postprocess_Custom(
		const wi::graphics::Shader& computeshader,
		const wi::graphics::Texture& input,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd,
		const XMFLOAT4& params0 = XMFLOAT4(0, 0, 0, 0),
		const XMFLOAT4& params1 = XMFLOAT4(0, 0, 0, 0),
		const char* debug_name = "Postprocess_Custom"
	);

	void YUV_to_RGB(
		const wi::graphics::Texture& input,
		int input_subresource_luminance,
		int input_subresource_chrominance,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);

	// This performs copies from separate depth and stencil shader resource textures
	//	into hardware depthStencil buffer that supports depth/stencil testing
	//	This is only supported by QUEUE_GRAPHICS!
	//	stencil_bits_to_copy : bitmask can be specified to mask out stencil bits that will be copied
	//	depthstencil_already_cleared : if false, it will be fully cleared if required; if true, it will be left intact
	void CopyDepthStencil(
		const wi::graphics::Texture* input_depth,
		const wi::graphics::Texture* input_stencil,
		const wi::graphics::Texture& output_depth_stencil,
		wi::graphics::CommandList cmd,
		uint8_t stencil_bits_to_copy = 0xFF,
		bool depthstencil_already_cleared = false
	);

	// The input texture mask is scaled into the stencil of the current render pass with the specified viewport
	void ScaleStencilMask(
		const wi::graphics::Viewport& vp,
		const wi::graphics::Texture& input,
		wi::graphics::CommandList cmd
	);

	// Extract stencil from a depth stencil texture into a R8_UINT format texture
	void ExtractStencil(
		const wi::graphics::Texture& input_depthstencil,
		const wi::graphics::Texture& output,
		wi::graphics::CommandList cmd
	);

	// Render the scene with ray tracing
	void RayTraceScene(
		const wi::scene::Scene& scene,
		const wi::graphics::Texture& output,
		int accumulation_sample,
		wi::graphics::CommandList cmd,
		const wi::graphics::Texture* output_albedo = nullptr,
		const wi::graphics::Texture* output_normal = nullptr,
		const wi::graphics::Texture* output_depth = nullptr,
		const wi::graphics::Texture* output_stencil = nullptr,
		const wi::graphics::Texture* output_depth_stencil = nullptr,
		const wi::graphics::Texture* output_primitiveID = nullptr
	);
	// Render the scene BVH with ray tracing to the screen
	void RayTraceSceneBVH(const wi::scene::Scene& scene, wi::graphics::CommandList cmd);

	// Render occluders against a depth buffer
	void OcclusionCulling_Reset(const Visibility& vis, wi::graphics::CommandList cmd);
	void OcclusionCulling_Render(const wi::scene::CameraComponent& camera, const Visibility& vis, wi::graphics::CommandList cmd);
	void OcclusionCulling_Resolve(const Visibility& vis, wi::graphics::CommandList cmd);

	void ComputeReprojectedDepthPyramid(
		const wi::graphics::Texture& input_depth,
		const wi::graphics::Texture& input_velocity,
		const wi::graphics::Texture& output_depth_pyramid,
		wi::graphics::CommandList cmd
	);

	enum MIPGENFILTER
	{
		MIPGENFILTER_POINT,
		MIPGENFILTER_LINEAR,
		MIPGENFILTER_GAUSSIAN,
	};
	struct MIPGEN_OPTIONS
	{
		int arrayIndex = -1;
		const wi::graphics::Texture* gaussian_temp = nullptr;
		bool preserve_coverage = false;
		bool wide_gauss = false;
	};
	void GenerateMipChain(const wi::graphics::Texture& texture, MIPGENFILTER filter, wi::graphics::CommandList cmd, const MIPGEN_OPTIONS& options = {});

	// Compress a texture into Block Compressed format
	//	texture_src	: source uncompressed texture
	//	texture_bc	: destination comporessed texture, must be a supported BC format (BC1/BC3/BC4/BC5/BC6H_UFLOAT)
	//	Currently this will handle simple Texture2D with mip levels, and additionally BC6H cubemap
	void BlockCompress(const wi::graphics::Texture& texture_src, const wi::graphics::Texture& texture_bc, wi::graphics::CommandList cmd, uint32_t dst_slice_offset = 0);

	enum BORDEREXPANDSTYLE
	{
		BORDEREXPAND_DISABLE,
		BORDEREXPAND_WRAP,
		BORDEREXPAND_CLAMP,
	};
	// Performs copy operation even between different texture formats
	//	NOTE: DstMIP can be specified as -1 to use main subresource, otherwise the subresource (>=0) must have been generated explicitly!
	//	Can also expand border region according to desired sampler func
	void CopyTexture2D(
		const wi::graphics::Texture& dst, int DstMIP, int DstX, int DstY,
		const wi::graphics::Texture& src, int SrcMIP, int SrcX, int SrcY,
		wi::graphics::CommandList cmd,
		BORDEREXPANDSTYLE borderExpand = BORDEREXPAND_DISABLE,
		bool srgb_convert = false
	);

	void DrawWaterRipples(const Visibility& vis, wi::graphics::CommandList cmd);


	void DrawWaveEffect(const XMFLOAT4& color, wi::graphics::CommandList cmd);



	// GGMAX 3.66: allow the shadow atlas to shrink ONCE, the next time the packer asks for at most
	// half of it. The allocation is otherwise grow-only, so one light-heavy level pins its size
	// (260 MB on the hub demos) for the rest of the process.
	// Call at a level load. It only sets a flag, so it is safe from anywhere and at any point in
	// the frame - the resize itself happens where every other atlas resize already happens.
	// ⚠ Do NOT "improve" this by releasing the atlas at the call site: the rebuild lands in the
	// same frame, before the incoming level's visuals are applied, and captures the OUTGOING
	// level's cascade resolution. Reasoning and the trace are at the definition.
	void GG_ArmShadowAtlasShrink();

	void SetShadowProps2D(int max_resolution);
	void SetShadowPropsCube(int max_resolution);
	// GGMAX 2.07: spot/rect shadow resolution knob (was riding SetShadowProps2D = the sun cascade res).
	void SetShadowPropsSpot(int max_resolution);
	// GG: cap local shadow casters per frame (revives iShadowSpotMax/iShadowPointMax). -1 uncapped, 0 off.
	// GGMAX 2.07: split per type — spot/rect casters compete against maxSpotShadows, point casters
	// against maxPointShadows (one shared pool fed by the point knob made the spot knob dead).
	void SetLocalShadowBudget(int maxSpotShadows, int maxPointShadows);
	void GetLocalShadowStats(int& granted, int& capped, int& rendered);
	// GGMAX BR-0006: full local-shadow atlas clears (every cached local shadow re-rendered) since startup
	uint32_t GetLocalShadowFullClearTotal();
	// GGMAX 2026-12-09: the latest main-view tile light stats (GG_TILESTAT_* in ShaderInterop_Renderer.h) and each local light's
	// OPAQUE tile count; returns the frame they were culled on (~0 = none yet). Only written while SetDebugLightCulling(true).
	uint64_t GetTileLightStats(uint32_t stats[GG_TILESTAT_COUNT], wi::vector<std::pair<wi::ecs::Entity, uint32_t>>& perLight);
	// GGMAX BR-0034: local shadow re-renders since startup, rects that kept their atlas place last pack, sticky fallbacks
	void GetLocalShadowLayoutStats(uint32_t& renderedTotal, uint32_t& stickyKept, uint32_t& stickyFailTotal);
	// GGMAX BR-0034 part A: granted cached lights unseen at the last decision, re-renders skipped while unseen (total),
	// catch-up renders on being seen again (total), lights waiting for one, frames since the feedback used (-1 = none)
	void GetLocalShadowUnseenStats(uint32_t& unseenNow, uint32_t& skippedTotal, uint32_t& revealTotal, uint32_t& staleNow, int& feedbackAge);
	// GG Phase 2: cache static local shadows (render once, reuse atlas texels until something changes).
	void SetLocalShadowCachingEnabled(bool value);
	bool GetLocalShadowCachingEnabled();
	void InvalidateLocalShadows();
	// GG: keep object shadows out of the far directional cascades (DX11 parity). On by default.
	void SetShadowFarCascadeCull(bool value);
	bool GetShadowFarCascadeCull();

	enum WIREFRAME_MODE
	{
		WIREFRAME_DISABLED = 0,
		WIREFRAME_ONLY = 1,
		WIREFRAME_OVERLAY = 2,
	};

	void SetWireRender(bool value);
	bool IsWireRender();
	void SetWireframeMode(WIREFRAME_MODE mode);
	WIREFRAME_MODE GetWireframeMode();
	void SetToDrawDebugBoneLines(bool param);
	bool GetToDrawDebugBoneLines();
	void SetToDrawDebugPartitionTree(bool param);
	bool GetToDrawDebugPartitionTree();
	bool GetToDrawDebugEnvProbes();
	void SetToDrawDebugEnvProbes(bool value);
	// GGMAX 2.75 (#155): scale for the debug env-probe mirror spheres (default 1 = stock unit
	// sphere). The game sets this so a picked probe marker shows a LARGE accurate preview of
	// the captured cube (the legacy %probe marker ball's own PBR shading is misleading).
	void SetDebugEnvProbeSphereScale(float value);
	// GGMAX 2.76 (#158): restrict the mirror spheres to the ONE probe near this point. Stock
	// draws a sphere for every probe in the scene, which was harmless at the unit scale but
	// grew every probe in the level the moment 2.75 made the spheres marker-sized. radius <= 0
	// restores the stock all-probes behaviour (used by the SET_DEBUGPROBES harness command).
	void SetDebugEnvProbeFocus(float x, float y, float z, float radius);
	// GGMAX 2.89 (#157): PROBE INSPECTION MODE. The debug env-probe sphere (cubeMapPS) is a RAW
	// MIRROR of a cube at a chosen mip — no Fresnel, no roughness, no parallax, no brightness
	// scaling. That is why a picked probe always previews clean while the %probe marker ball
	// (a dielectric PBR surface reading roughness*mipcount) looks black and shows circles.
	// This mode re-points that same trustworthy sphere so the two cubes can be compared like
	// for like, in one pose, on one ball:
	//   mode 0 = OFF, stock behaviour (sphere per probe / focused probe, always mip 0)
	//   mode 1 = draw ONE sphere showing the GLOBAL cube — probes[0].texture, which is exactly
	//            what the shaders read as GetScene().globalprobe (wiScene.cpp:1007)
	//   mode 2 = draw ONE sphere showing the LOCAL cube of the probe at that same spot
	// mip = the level cubeMapPS samples (0 = the unfiltered capture; >0 walks the filtered
	// chain, which is where the BRDF prefilter's artifacts live).
	// Placement: the focused probe if the game has focused one (a picked marker), otherwise
	// hovering in front of the camera so the mode works with no marker picked at all.
	void SetProbeView(int mode, float mip);
	int GetProbeViewMode();
	void SetToDrawDebugEmitters(bool param);
	bool GetToDrawDebugEmitters();
	void SetToDrawDebugForceFields(bool param);
	bool GetToDrawDebugForceFields();
	void SetToDrawDebugCameras(bool param);
	bool GetToDrawDebugCameras();
	void SetToDrawDebugColliders(bool param);
	bool GetToDrawDebugColliders();
	void SetToDrawDebugSprings(bool param);
	bool GetToDrawDebugSprings();
	bool GetToDrawGridHelper();
	void SetToDrawGridHelper(bool value);
	bool GetToDrawVoxelHelper();
	void SetToDrawVoxelHelper(bool value, int clipmap_level);
	void SetDebugLightCulling(bool enabled);
	bool GetDebugLightCulling();
	void SetAdvancedLightCulling(bool enabled);
	bool GetAdvancedLightCulling();
	void SetVariableRateShadingClassification(bool enabled);
	bool GetVariableRateShadingClassification();
	void SetVariableRateShadingClassificationDebug(bool enabled);
	bool GetVariableRateShadingClassificationDebug();
	void SetOcclusionCullingEnabled(bool enabled);
	bool GetOcclusionCullingEnabled();
	void SetTemporalAAEnabled(bool enabled);
	bool GetTemporalAAEnabled();
	void SetTemporalAADebugEnabled(bool enabled);
	bool GetTemporalAADebugEnabled();
	void SetFreezeCullingCameraEnabled(bool enabled);
	bool GetFreezeCullingCameraEnabled();
	void SetVXGIEnabled(bool enabled);
	bool GetVXGIEnabled();
	void SetVXGIReflectionsEnabled(bool enabled);
	bool GetVXGIReflectionsEnabled();
	void SetGameSpeed(float value);
	float GetGameSpeed();
	// GGMAX 1.67: triangles submitted to the main camera color pass (opaque+transparent,
	// once per subset) during the last completed frame — for the game's Performance HUD.
	uint64_t GG_GetMainCameraPolyCount();
	void SetShadowsEnabled(bool value);
	bool IsShadowsEnabled();
	//GGMAX delayed shadow cascades: directional cascades refresh at staggered
	//per-cascade rates (production DX11 parity); skipped cascades keep their
	//atlas contents + frozen matrices. Default off = stock behaviour.
	void SetDelayedShadowCascadesEnabled(bool value);
	bool GetDelayedShadowCascadesEnabled();
	std::string GG_DelayedShadowStats(bool reset);   // GGMAX 3.165 instrument (harness DELAYED_SHADOW_STATS)
	void InvalidateDelayedShadowCascades(); // force a full refresh (sun moved, cascade splits changed, level load)
	void SetDelayedShadowCascadeInterval(int frames); // GG: far-cascade (1..N) refresh period in frames — 2=default delayed shadows, 4="Laptop" (twice as aggressive); clamped >=2
	int GetDelayedShadowCascadeInterval();
	void SetRaytraceBounceCount(uint32_t bounces);
	uint32_t GetRaytraceBounceCount();
	void SetRaytraceDebugBVHVisualizerEnabled(bool value);
	bool GetRaytraceDebugBVHVisualizerEnabled();
	void SetRaytracedShadowsEnabled(bool value);
	bool GetRaytracedShadowsEnabled();
	void SetTessellationEnabled(bool value);
	bool GetTessellationEnabled();
	void SetDisableAlbedoMaps(bool value);
	bool IsDisableAlbedoMaps();
	void SetForceDiffuseLighting(bool value);
	bool IsForceDiffuseLighting();
	void SetDebugNormalVis(bool value);
	bool IsDebugNormalVis();
	void SetScreenSpaceShadowsEnabled(bool value);
	bool GetScreenSpaceShadowsEnabled();
	void SetSurfelGIEnabled(bool value);
	bool GetSurfelGIEnabled();
	void SetSurfelGIDebugEnabled(SURFEL_DEBUG value);
	SURFEL_DEBUG GetSurfelGIDebugEnabled();
	void SetDDGIEnabled(bool value);
	bool GetDDGIEnabled();
	void SetDDGIDebugEnabled(bool value);
	bool GetDDGIDebugEnabled();
	void SetDDGIRayCount(uint32_t value);
	uint32_t GetDDGIRayCount();
	void SetDDGIBlendSpeed(float value);
	float GetDDGIBlendSpeed();
	void SetGIBoost(float value);
	float GetGIBoost();
	void SetMeshShaderAllowed(bool value);
	bool IsMeshShaderAllowed();
	void SetMeshletOcclusionCullingEnabled(bool value);
	bool IsMeshletOcclusionCullingEnabled();
	void Workaround( const int bug, wi::graphics::CommandList cmd);
	void SetCapsuleShadowEnabled(bool value);
	bool IsCapsuleShadowEnabled();
	void SetCapsuleShadowAngle(float value); // cone angle in radians
	float GetCapsuleShadowAngle();
	void SetCapsuleShadowFade(float value);
	float GetCapsuleShadowFade();
	void SetShadowLODOverrideEnabled(bool value); // Allow shadowmap rendering to request custom LOD for objects (can result in shadow mismatch, but increased GPU performance)
	bool IsShadowLODOverrideEnabled();

	// Gets pick ray according to the current screen resolution and pointer coordinates. Can be used as input into RayIntersectWorld()
	wi::primitive::Ray GetPickRay(long cursorX, long cursorY, const wi::Canvas& canvas, const wi::scene::CameraComponent& camera = wi::scene::GetCamera());


	// Add box to render in next frame. It will be rendered in DrawDebugWorld()
	void DrawBox(const wi::primitive::AABB& aabb, const XMFLOAT4& color = XMFLOAT4(1, 1, 1, 1), bool depth = true);
	void DrawBox(const XMMATRIX& boxMatrix, const XMFLOAT4& color = XMFLOAT4(1, 1, 1, 1), bool depth = true);
	void DrawBox(const XMFLOAT4X4& boxMatrix, const XMFLOAT4& color = XMFLOAT4(1, 1, 1, 1), bool depth = true);
	void DrawBox(const BoundingOrientedBox& obb, const XMFLOAT4& color = XMFLOAT4(1,1,1,1), bool depth = true);
	// Add sphere to render in next frame. It will be rendered in DrawDebugWorld()
	void DrawSphere(const wi::primitive::Sphere& sphere, const XMFLOAT4& color = XMFLOAT4(1, 1, 1, 1), bool depth = true);
	// Add capsule to render in next frame. It will be rendered in DrawDebugWorld()
	void DrawCapsule(const wi::primitive::Capsule& capsule, const XMFLOAT4& color = XMFLOAT4(1, 1, 1, 1), bool depth = true);

	struct RenderableLine
	{
		XMFLOAT3 start = XMFLOAT3(0, 0, 0);
		XMFLOAT3 end = XMFLOAT3(0, 0, 0);
		XMFLOAT4 color_start = XMFLOAT4(1, 1, 1, 1);
		XMFLOAT4 color_end = XMFLOAT4(1, 1, 1, 1);
	};
	// Add line to render in the next frame. It will be rendered in DrawDebugWorld()
	void DrawLine(const RenderableLine& line, bool depth = false);

	struct RenderableLine2D
	{
		XMFLOAT2 start = XMFLOAT2(0, 0);
		XMFLOAT2 end = XMFLOAT2(0, 0);
		XMFLOAT4 color_start = XMFLOAT4(1, 1, 1, 1);
		XMFLOAT4 color_end = XMFLOAT4(1, 1, 1, 1);
	};
	// Add 2D line to render in the next frame. It will be rendered in DrawDebugWorld() in screen space
	void DrawLine(const RenderableLine2D& line);

	void DrawAxis(const XMMATRIX& matrix, float size, bool depth = false);

	struct RenderablePoint
	{
		XMFLOAT3 position = XMFLOAT3(0, 0, 0);
		float size = 1.0f;
		XMFLOAT4 color = XMFLOAT4(1, 1, 1, 1);
	};
	// Add point to render in the next frame. It will be rendered in DrawDebugWorld() as an X
	void DrawPoint(const RenderablePoint& point, bool depth = false);

	struct RenderableTriangle
	{
		XMFLOAT3 positionA = XMFLOAT3(0, 0, 0);
		XMFLOAT4 colorA = XMFLOAT4(1, 1, 1, 1);
		XMFLOAT3 positionB = XMFLOAT3(0, 0, 0);
		XMFLOAT4 colorB = XMFLOAT4(1, 1, 1, 1);
		XMFLOAT3 positionC = XMFLOAT3(0, 0, 0);
		XMFLOAT4 colorC = XMFLOAT4(1, 1, 1, 1);
	};
	// Add triangle to render in the next frame. It will be rendered in DrawDebugWorld()
	void DrawTriangle(const RenderableTriangle& triangle, bool wireframe = false, bool depth = true);

	struct DebugTextParams
	{
		XMFLOAT3 position = XMFLOAT3(0, 0, 0);
		int pixel_height = 32;
		float scaling = 1;
		XMFLOAT4 color = XMFLOAT4(1, 1, 1, 1);
		enum FLAGS // do not change values, it's bound to lua manually!
		{
			NONE = 0,
			DEPTH_TEST = 1 << 0,		// text can be occluded by geometry
			CAMERA_FACING = 1 << 1,		// text will be rotated to face the camera
			CAMERA_SCALING = 1 << 2,	// text will be always the same size, independent of distance to camera
		};
		uint32_t flags = NONE;
	};
	// Add text to render in the next frame. It will be rendered in DrawDebugWorld()
	//	The memory to text doesn't need to be retained by the caller, as it will be copied internally
	void DrawDebugText(const char* text, const DebugTextParams& params);

	struct PaintRadius
	{
		wi::ecs::Entity objectEntity = wi::ecs::INVALID_ENTITY;
		int subset = -1;
		uint32_t uvset = 0;
		float radius = 0;
		XMUINT2 center = {};
		XMUINT2 dimensions = {};
		float rotation = 0;
		uint shape = 0; // 0: circle, 1 : square
	};
	void DrawPaintRadius(const PaintRadius& paintrad);

	struct PaintTextureParams
	{
		wi::graphics::Texture editTex; // UAV writable texture
		wi::graphics::Texture brushTex; // splat texture (optional)
		wi::graphics::Texture revealTex; // mask texture that can be revealed (optional)
		PaintTexturePushConstants push = {}; // shader parameters
	};
	void PaintIntoTexture(const PaintTextureParams& params);
	wi::Resource CreatePaintableTexture(uint32_t width, uint32_t height, uint32_t mips = 0, wi::Color initialColor = wi::Color::Transparent());

	struct PaintDecalParams
	{
		wi::ecs::Entity objectEntity = wi::ecs::INVALID_ENTITY;
		XMFLOAT4X4 decalMatrix = wi::math::IDENTITY_MATRIX;
		wi::graphics::Texture in_texture;
		wi::graphics::Texture out_texture;
		float slopeBlendPower = 0;
	};
	// Render a decal into a texture mapped onto a mesh (supports skinned mesh)
	//	objectEntity : entity that has an ObjectComponent in the scene
	//	decalMatrix : decal projection matrix in world space
	//	in_texture : texture containing the source decal
	//	out_texture : texture containing the result decal(s) wrapped onto the object
	void PaintDecalIntoObjectSpaceTexture(const PaintDecalParams& params);

	// Add voxel grid to be drawn in debug rendering phase.
	//	WARNING: This retains pointer until next call to DrawDebugScene(), so voxel grid must not be destroyed until then!
	void DrawVoxelGrid(const wi::VoxelGrid* voxelgrid);

	// Add path query to be drawn in debug rendering phase.
	//	WARNING: This retains pointer until next call to DrawDebugScene(), so path query must not be destroyed until then!
	void DrawPathQuery(const wi::PathQuery* pathquery);

	// Add trail to be drawn in debug rendering phase.
	//	WARNING: This retains pointer until next call to DrawDebugScene(), so trail must not be destroyed until then!
	void DrawTrail(const wi::TrailRenderer* trail);

	// Add a texture that should be mipmapped whenever it is feasible to do so
	void AddDeferredMIPGen(const wi::graphics::Texture& texture, bool preserve_coverage = false);
	void AddDeferredBlockCompression(const wi::graphics::Texture& texture_src, const wi::graphics::Texture& texture_bc);

	struct CustomShader
	{
		std::string name;
		uint32_t filterMask = wi::enums::FILTER_OPAQUE;
		wi::graphics::PipelineState pso[wi::enums::RENDERPASS_COUNT] = {};
		// GGMAX BR-0008: true = materials using this shader draw with the engine's own object pipeline in every pass
		// (PBR, opaque, double-sided, the material's own alpha test - DX11's AddPipelineDesc for "Tree Animate
		// Doublesided"), and pso[] is ignored. The shader keeps its slot, its name and its filterMask, so a saved
		// customShaderID still means the same shader. For GG shaders that the DX12 API cannot build a full pipeline for.
		bool ggStockPipeline = false;
		// GGMAX BR-0027: non-null = materials using this shader draw in RENDERPASS_MAIN only, with the engine's own
		// object pipeline for PBR / BLENDMODE_ALPHA / cull BACK (VS, input, depth-read transparent states - DX11's
		// AddPipelineDesc(MAIN, PBR, ALPHA, DOUBLESIDED_DISABLED)) and THIS pixel shader in place of the stock one; pso[]
		// is ignored and every other pass skips the material. For GG pixel-shader-only custom shaders ("grid Object").
		// The Shader must outlive the renderer (GG keeps it in a global).
		const wi::graphics::Shader* ggStockPS = nullptr;
	};
	// Registers a custom shader that can be set to materials. 
	//	Returns the ID of the custom shader that can be used with MaterialComponent::SetCustomShaderID()
	int RegisterCustomShader(const CustomShader& customShader);
	const wi::vector<CustomShader>& GetCustomShaders();

	// Thread-local barrier batching helpers:
	void PushBarrier(const wi::graphics::GPUBarrier& barrier);
	void FlushBarriers(wi::graphics::CommandList cmd);

	// Custom scene draw callbacks for game integration (shadow maps and env probes)
	extern void (*customDraw_ShadowMap)(const wi::primitive::Frustum*, int cascade, wi::graphics::CommandList);
	extern void (*customDraw_EnvProbe)(const wi::primitive::Sphere*, const wi::primitive::Frustum*, uint32_t frustum_count, wi::graphics::CommandList);

	// GGMAX 1.62c: raster tangents from bind-pose buffers instead of skinned streamout
	// (diagnostic lever for the per-load tangent-w instability; harness SET_BINDPOSE_TAN)
	extern bool gg_force_bindpose_tangents;
	// GGMAX 1.62e: wetmap update pass kill-switch (streamout-stomp suspect A/B; SET_WETMAPS)
	extern bool gg_wetmap_updates_enabled;
	extern int gg_terrain_wetmap_cull;               // GGMAX 3.159 (BR-0009 FPS): skip terrain wetmaps that cannot change
	extern float gg_terrain_wetmap_wave_bound;
	extern int gg_terrain_wetmap_interval;           // GGMAX 3.175: chunks the water surface cannot touch: once in this many frames
	extern std::atomic<uint64_t> gg_dbg_wetmap_waiting;
	extern int gg_grass_wetmap_dry_once;             // GGMAX 3.175: force-dry a grass system once, not every frame
	extern std::atomic<uint64_t> gg_dbg_wetmap_hair_dispatched, gg_dbg_wetmap_hair_vertices, gg_dbg_wetmap_hair_skipped;
	extern int gg_terrain_reflection_lod_offset; // GGMAX 3.159 (BR-0009 FPS)
	extern bool gg_reflection_cull_below;         // GGMAX 3.179
	extern float gg_reflection_min_pixels;        // GGMAX 3.179
	extern int gg_reflection_object_lod_offset;   // GGMAX 3.179
	extern int gg_reflection_plain_terrain;      // GGMAX 3.179
	extern bool gg_reflection_crop;              // GGMAX 3.179: draw only the part of the reflection the visible water uses
	extern float gg_reflection_crop_margin;      // in screen uv
	extern XMFLOAT4 gg_dbg_refl_crop;            // last crop, ndc x0 y0 x1 y1 of the main view; gg_dbg_refl_crop_why: 0 cropped, else why full
	extern int gg_dbg_refl_crop_why;
	void GG_ReflectionBounds(const wi::graphics::GPUBuffer& output, XMUINT2 resolution, float water_height, float wave_height, wi::graphics::CommandList cmd);
	extern bool gg_terrain_tile_cull;             // GGMAX 3.180: draw only the tiles of a near terrain detail mesh that the view / shadow map sees
	extern std::atomic<uint64_t> gg_dbg_tile_tris[2]; // running totals: [0] triangles of the tiled meshes' draws, [1] of them drawn
	extern int gg_dbg_sunshadow_capture;          // GGMAX 3.180: harness - 1 = copy the next sun shadow's casters (object index, cascade mask)
	extern wi::vector<std::pair<uint32_t, uint32_t>> gg_dbg_sunshadow_list;
	extern int gg_dbg_refl_capture;               // GGMAX 3.179: harness - 1 = copy the next planar reflection's object list to gg_dbg_refl_list
	extern wi::vector<uint32_t> gg_dbg_refl_list;
	extern std::atomic<uint32_t> gg_dbg_refl_below, gg_dbg_refl_small, gg_dbg_refl_kept; // GGMAX 3.179: last frame's planar reflection cull
	extern std::atomic<uint64_t> gg_dbg_wetmap_dispatched, gg_dbg_wetmap_vertices, gg_dbg_wetmap_skip_dry, gg_dbg_wetmap_skip_deep;
	extern std::atomic<uint64_t> gg_dbg_terrain_tris[wi::enums::RENDERPASS_COUNT][2]; // GGMAX 3.159: terrain triangles per pass [main cam, other]

};

