#include "wiScene.h"
#include <intrin.h> // GGMAX 1.81: _ReturnAddress() for the Scene::Update caller tracer
#include "wiTextureHelper.h"
#include "wiResourceManager.h"
#include "wiPhysics.h"
#include "wiRenderer.h"
#include "wiJobSystem.h"
#include "wiSpinLock.h"
#include "wiHelper.h"
#include "wiBacklog.h"
#include "wiTimer.h"
#include "wiUnorderedMap.h"
#include "wiLua.h"
#include "wiAllocator.h"
#include "wiProfiler.h"

// GGMAX 2.71: false = the anim-rotation sanitizer still HEALS, but writes no
// anim_garbage.txt (fires on stock content — parrot load-time shear — so standalones
// with producelogfiles=0 must not drop it in players' folders; set via GGSetDiagTraceFiles)
bool gg_anim_garbage_file = true;
// BR-0032: 1 (default) = a mode-2 preframe (lip sync) eases from last frame's pose, as DX11; 0 = the pre-fix
// DX12 blend from this frame's animation pose. A/B lever only (harness SET_LIPSYNC_SMOOTH).
int gg_preframe2_fromprev = 1;

#include <mutex> // GGMAX DIAG: corrupt-geometry tripwire
#include <cmath> // GGMAX DIAG: std::isfinite
#include <algorithm> // GGMAX 1.68: std::sort for front-to-back ray candidates

#include "shaders/ShaderInterop_SurfelGI.h"
#include "shaders/ShaderInterop_DDGI.h"

#if __has_include(<sanitizer/asan_interface.h>)
#include <sanitizer/asan_interface.h>
#else
#define ASAN_UNPOISON_MEMORY_REGION(ptr,size)
#endif

using namespace wi::ecs;
using namespace wi::enums;
using namespace wi::graphics;
using namespace wi::primitive;

namespace wi::scene
{
	// GGMAX PROTOTYPE (BR-0009 round 7): object entity -> the mesh the renderer draws instead of object.meshID (wiTerrain
	// near-camera detail meshes). Empty = stock.
	wi::unordered_map<wi::ecs::Entity, wi::ecs::Entity> gg_detail_render_mesh;

	static constexpr uint32_t small_subtask_groupsize = 256u;

	// GGMAX 1.55: global env-probe brightness multiplier (1 = stock), set by the game's
	// "Global Probe Brightness" slider; consumed in lightingHF EnvironmentReflection_Global.
	float gg_envprobe_brightness = 1.0f;
	// GGMAX 3.148: "Specular Shine", set by the game's Visuals slider (1 = stock, 0 = DX11-like highlight);
	// consumed in brdf.hlsli BRDF_GetSpecular and lightingHF.hlsli GGShineEnvScale.
	float gg_specular_shine = 1.0f;
	// GGMAX 2.89 (#157): env-probe parallax precision / policy.
	//   0 = stock half (reproduces the fp16 overflow defect)
	//   1 = float precision, parallax kept
	//   2 = float + magenta map of where the stock half math would overflow
	//   3 = float + NO parallax on level-sized boxes  <-- DEFAULT (Lee's call, 08-18)
	// 3 is the default because parallax-correcting against a box that encloses the whole level
	// is not modelling anything physical: it drags the reflected horizon by however far the
	// surface sits from the probe centre (the map origin), so the look becomes position
	// dependent. DX11 never did it. See EnvironmentReflection_Local in lightingHF.hlsli.
	int gg_probeparallax = 3;
	// GGMAX 2.89 (#157): 1 = ignore local probes, everything reads the global cube (isolation
	// lever; reproduces the marker ball's circles without needing a mouse drag).
	int gg_probeonlyglobal = 0;

	// GGMAX 2.15 (2026-08-09): per-system attribution inside Scene::Update.
	//
	// WHY THIS EXISTS: the stage ranges (Scene-S1/S2/S4) are the finest attribution normally
	// possible here, because every RunXUpdateSystem(ctx) only DISPATCHES jobs and returns —
	// the whole cost then lands in the single jobsystem::Wait(ctx) that closes the stage. So
	// wrapping the calls in profiler ranges the ordinary way measures ~0 for all of them.
	// That is exactly why Switch Escape showed "Scene-S1 0.91 ms" with only 0.03 ms of named
	// children and no way to tell whether it was transforms, physics or animation.
	//
	// With gg_scene_serial_profile set, each instrumented system gets its OWN Wait + range.
	// The frame gets slower (systems can no longer overlap across workers), so the TOTAL is
	// inflated and must not be compared against a normal frame — but the SHARES are real,
	// which is what naming a pole requires. Pure diagnostic: never ship it enabled.
	// Harness: SET_SCENESERIAL 0|1.
	int gg_scene_serial_profile = 0;

	// GGMAX 2.18 (2026-08-10): parallelise the per-frame "blank every instance slot" pass in
	// Scene::Update (see the comment at its use site). Stock Wicked does it on ONE worker;
	// this spreads the identical writes across the pool. Behaviour-neutral by construction —
	// same bytes, same slots, only the scheduling differs. Default 0 while it is being A/B'd.
	// Harness: SET_INSTINIT 0|1.
	bool gg_instinit_parallel = false;

	// Run a Scene::Update system, optionally serialised + timed. Variadic so call expressions
	// containing commas (RunPhysicsUpdateSystem(ctx, *this, dt)) pass through intact.
	#define GG_SCENE_SYS(label, ...)                                              \
		do {                                                                      \
			if (gg_scene_serial_profile) {                                        \
				auto gg_sys_range_ = wi::profiler::BeginRangeCPU("SU-" label);    \
				__VA_ARGS__;                                                      \
				wi::jobsystem::Wait(ctx);                                         \
				wi::profiler::EndRange(gg_sys_range_);                            \
			} else {                                                              \
				__VA_ARGS__;                                                      \
			}                                                                     \
		} while (0)

	// GGMAX 1.81: Scene::Update caller tracer.
	//
	// The performance panel shows every Scene::Update-internal range ("Scene-S1 Anim+Transform",
	// "Animations", …) with a hit count of 3 per frame, and reading the code cannot settle WHICH
	// three callers those are — two of the three game-side scene.Update(0) sites turned out to be
	// one-off setup. So record it instead of arguing about it.
	//
	// Each entry captures the RETURN ADDRESS (symbolized game-side, where dbghelp already lives
	// for the crash logger), the Scene INSTANCE (which distinguishes "one scene updated three
	// times" from "three different scenes updated once each" — a completely different problem),
	// the frame number and dt. Cost is a handful of stores per call, three times a frame.
	struct GGSceneUpdateCall
	{
		const void* ret = nullptr;
		const void* scene = nullptr;
		unsigned long long frame = 0;
		float dt = 0;
	};
	static GGSceneUpdateCall gg_scene_update_calls[128];
	static std::atomic<unsigned int> gg_scene_update_cursor{ 0 };

	// Copies out the most recent records, oldest first. Returns how many were written.
	unsigned int GG_GetSceneUpdateCalls(const void** out_ret, const void** out_scene,
		unsigned long long* out_frame, float* out_dt, unsigned int max_out)
	{
		const unsigned int total = gg_scene_update_cursor.load();
		const unsigned int cap = (unsigned int)(sizeof(gg_scene_update_calls) / sizeof(gg_scene_update_calls[0]));
		const unsigned int have = total < cap ? total : cap;
		const unsigned int want = have < max_out ? have : max_out;
		for (unsigned int i = 0; i < want; ++i)
		{
			// walk back `want` entries from the write cursor, then forward
			const unsigned int idx = (total - want + i) % cap;
			out_ret[i] = gg_scene_update_calls[idx].ret;
			out_scene[i] = gg_scene_update_calls[idx].scene;
			out_frame[i] = gg_scene_update_calls[idx].frame;
			out_dt[i] = gg_scene_update_calls[idx].dt;
		}
		return want;
	}

	// GGMAX 3.28: consecutive-occluded-frame window for occlusion culling, as a bitmask.
	// Default 8 frames. Stock Wicked used all 32, which cannot be met while the camera turns -
	// see the long note at OcclusionResult::IsOccluded() in wiScene.h.
	uint32_t gg_occlusion_history_mask = 0xFFu;
	float gg_occlusion_margin = 0.0f;                  // GGMAX BR-0046, see wiScene.h
	std::atomic<uint32_t> gg_occlusion_pops{ 0 };      // GGMAX BR-0046 instrument
	std::atomic<uint32_t> gg_occlusion_culls{ 0 };     // GGMAX BR-0046 instrument
	bool gg_occlusion_instrument = false;              // GGMAX BR-0046: set by the harness (OCCLUSION_POPS)
	bool gg_occlusion_second_chance = false;           // GGMAX BR-0056, see wiScene.h (the game pushes the per-level value)
	float gg_occlusion_near_radius = 0.0f;             // GGMAX BR-0056, see wiScene.h
	std::atomic<uint32_t> gg_occlusion_second_chance_draws{ 0 }; // GGMAX BR-0056 instrument
	std::atomic<uint32_t> gg_occlusion_near_kept{ 0 };           // GGMAX BR-0056 instrument
	bool gg_occlusion_force_all = false;               // GGMAX BR-0056: harness positive control only
	bool gg_occlusion_sc_invert_test = false;          // GGMAX BR-0056: harness predicate control only

	bool gg_ocean_wets_surfaces = true; // GGMAX 3.185
	uint32_t gg_texture_feedback_interval = 4; // GGMAX 3.185
	uint32_t gg_occlusion_query_interval = 4; // GGMAX 3.185
	void Scene::Update(float dt)
	{
		GraphicsDevice* device = wi::graphics::GetDevice();
		{
			const unsigned int slot = gg_scene_update_cursor.fetch_add(1, std::memory_order_relaxed)
				% (unsigned int)(sizeof(gg_scene_update_calls) / sizeof(gg_scene_update_calls[0]));
			gg_scene_update_calls[slot].ret = _ReturnAddress();
			gg_scene_update_calls[slot].scene = this;
			gg_scene_update_calls[slot].frame = device != nullptr ? device->GetFrameCount() : 0;
			gg_scene_update_calls[slot].dt = dt;
		}
		cpu_gpu_mapped_resource_index = GetDevice()->GetBufferIndex(); // this is now saved so that the renderer knows the last resource index that the scene was updated with
		this->dt = dt;
		time += dt;

		wi::jobsystem::context ctx;

		// GGMAX 1.32: stage-level CPU attribution for Scene::Update (instrumentation only, free when profiler off).
		//	Stages are the natural jobsystem::Wait barriers of this function.
		wi::profiler::gg_trace_mark("scn-begin"); // GGMAX 2.61 gap decomposition
		auto gg_range_s1 = wi::profiler::BeginRangeCPU("Scene-S1 Anim+Transform");

		UpdateHumanoidFacings();

		// Script system runs first, because it could create new entities and components
		//	So GPU persistent resources need to be created accordingly for them too:
		RunScriptUpdateSystem(ctx);

		RunSplineUpdateSystem(ctx);

		ScanAnimationDependencies();

		// Terrains updates kick off:
		if (dt > 0)
		{
			// Because this also spawns render tasks, this must not be during dt == 0 (eg. background loading)
			// GGMAX 2.94f: honour the GG bridge's terrain idle gate here too. The bridge gated
			// only its OWN Generation_Update call, so this one kept walking all 625 chunks
			// every frame on a parked, settled scene - the gate was half-applied.
			//
			// CONSUME-AND-CLEAR, deliberately: the flag is a one-shot the bridge must re-arm
			// every frame. If the bridge ever stops running (host without it, a load path, an
			// early return added later) a sticky `true` would gate generation FOREVER and
			// terrain would never appear. Failing back to stock every-frame behaviour is the
			// only safe direction for this flag to rot in.
			const bool gg_skip_gen = wi::terrain::gg_skip_generation_update;
			wi::terrain::gg_skip_generation_update = false;
			for (size_t i = 0; i < terrains.GetCount(); ++i)
			{
				wi::terrain::Terrain& terrain = terrains[i];
				terrain.terrainEntity = terrains.GetEntity(i);
				terrain.scene = this;
				if (gg_skip_gen)
					continue;   // pointers above still refreshed; only the walk is skipped
				terrain.Generation_Update(camera);
			}
		}
		wi::profiler::gg_trace_mark("scn-terrain"); // GGMAX 2.61 gap decomposition

		// count colliders in background thread before procedural anim system
		wi::jobsystem::Execute(collider_bvh_workload, [this](wi::jobsystem::JobArgs args) {
			CountCPUandGPUColliders();
		});

		ScanSpringDependencies(); // after terrain, because this saves transform ptrs and terrain can add transforms

		StartBuildTopDownHierarchy();

		instanceArraySize = objects.GetCount() + hairs.GetCount() + emitters.GetCount();
		if (impostors.GetCount() > 0)
		{
			impostorInstanceOffset = uint32_t(instanceArraySize);
			instanceArraySize += 1;
		}
		if (weathers.GetCount() > 0 && weathers[0].rain_amount > 0)
		{
			rainInstanceOffset = uint32_t(instanceArraySize);
			instanceArraySize += 1;
		}
		if (instanceUploadBuffer[0].desc.size < (instanceArraySize * sizeof(ShaderMeshInstance)))
		{
			GPUBufferDesc desc;
			desc.stride = sizeof(ShaderMeshInstance);
			desc.size = desc.stride * instanceArraySize * 2; // *2 to grow fast
			desc.bind_flags = BindFlag::SHADER_RESOURCE;
			desc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
			if (!device->CheckCapability(GraphicsDeviceCapability::CACHE_COHERENT_UMA))
			{
				// Non-UMA: separate Default usage buffer
				device->CreateBuffer(&desc, nullptr, &instanceBuffer);
				device->SetName(&instanceBuffer, "Scene::instanceBuffer");

				// Upload buffer shouldn't be used by shaders with Non-UMA:
				desc.bind_flags = BindFlag::NONE;
				desc.misc_flags = ResourceMiscFlag::NONE;
			}

			desc.usage = Usage::UPLOAD;
			for (int i = 0; i < arraysize(instanceUploadBuffer); ++i)
			{
				device->CreateBuffer(&desc, nullptr, &instanceUploadBuffer[i]);
				device->SetName(&instanceUploadBuffer[i], "Scene::instanceUploadBuffer");
			}
		}
		if (instanceBuffer.IsValid()) // GGMAX 3.185: see GGDeltaUpload
		{
			if (gg_delta_instances.cpu.size() < instanceUploadBuffer[0].desc.size)
				gg_delta_instances.cpu.resize(instanceUploadBuffer[0].desc.size);
			instanceArrayMapped = (ShaderMeshInstance*)gg_delta_instances.cpu.data();
		}
		else
			instanceArrayMapped = (ShaderMeshInstance*)instanceUploadBuffer[cpu_gpu_mapped_resource_index].mapped_data;

		materialArraySize = materials.GetCount();
		if (impostors.GetCount() > 0)
		{
			impostorMaterialOffset = uint32_t(materialArraySize);
			materialArraySize += 1;
		}
		if (weathers.GetCount() > 0 && weathers[0].rain_amount > 0)
		{
			rainMaterialOffset = uint32_t(materialArraySize);
			materialArraySize += 1;
		}
		if (materialUploadBuffer[0].desc.size < (materialArraySize * sizeof(ShaderMaterial)))
		{
			GPUBufferDesc desc;
			desc.stride = sizeof(ShaderMaterial);
			desc.size = desc.stride * materialArraySize * 2; // *2 to grow fast
			desc.bind_flags = BindFlag::SHADER_RESOURCE;
			desc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
			if (!device->CheckCapability(GraphicsDeviceCapability::CACHE_COHERENT_UMA))
			{
				// Non-UMA: separate Default usage buffer
				device->CreateBuffer(&desc, nullptr, &materialBuffer);
				device->SetName(&materialBuffer, "Scene::materialBuffer");

				// Upload buffer shouldn't be used by shaders with Non-UMA:
				desc.bind_flags = BindFlag::NONE;
				desc.misc_flags = ResourceMiscFlag::NONE;
			}

			desc.usage = Usage::UPLOAD;
			for (int i = 0; i < arraysize(materialUploadBuffer); ++i)
			{
				device->CreateBuffer(&desc, nullptr, &materialUploadBuffer[i]);
				device->SetName(&materialUploadBuffer[i], "Scene::materialUploadBuffer");
			}
		}
		if (materialBuffer.IsValid()) // GGMAX 3.185: see GGDeltaUpload
		{
			if (gg_delta_materials.cpu.size() < materialUploadBuffer[0].desc.size)
				gg_delta_materials.cpu.resize(materialUploadBuffer[0].desc.size);
			materialArrayMapped = (ShaderMaterial*)gg_delta_materials.cpu.data();
		}
		else
			materialArrayMapped = (ShaderMaterial*)materialUploadBuffer[cpu_gpu_mapped_resource_index].mapped_data;

		gg_feedback_write = (gg_feedback_frame++ % std::max(1u, gg_texture_feedback_interval)) == 0; // GGMAX 3.185
		if (textureStreamingFeedbackBuffer.desc.size < materialArraySize * sizeof(uint32_t))
		{
			gg_feedback_write = true; // a new buffer holds nothing yet
			gg_feedback_frame = 1;
			GPUBufferDesc desc;
			desc.stride = sizeof(uint32_t);
			desc.size = desc.stride * materialArraySize * 2; // *2 to grow fast
			desc.bind_flags = BindFlag::UNORDERED_ACCESS;
			desc.format = Format::R32_UINT;
			device->CreateBuffer(&desc, nullptr, &textureStreamingFeedbackBuffer);
			device->SetName(&textureStreamingFeedbackBuffer, "Scene::textureStreamingFeedbackBuffer");

			// Readback buffer shouldn't be used by shaders:
			desc.usage = Usage::READBACK;
			desc.bind_flags = BindFlag::NONE;
			desc.misc_flags = ResourceMiscFlag::NONE;
			for (int i = 0; i < arraysize(textureStreamingFeedbackBuffer_readback); ++i)
			{
				device->CreateBuffer(&desc, nullptr, &textureStreamingFeedbackBuffer_readback[i]);
				device->SetName(&textureStreamingFeedbackBuffer_readback[i], "Scene::textureStreamingFeedbackBuffer_readback");
			}
		}
		textureStreamingFeedbackMapped = (const uint32_t*)textureStreamingFeedbackBuffer_readback[cpu_gpu_mapped_resource_index].mapped_data;

		// Occlusion culling read:
		if(wi::renderer::GetOcclusionCullingEnabled() && !wi::renderer::GetFreezeCullingCameraEnabled())
		{
			uint32_t minQueryCount = uint32_t(objects.GetCount() + lights.GetCount() + 1); // +1: ocean (don't know for sure if it exists yet before weather update)
			if (queryHeap.desc.query_count < minQueryCount)
			{
				GPUQueryHeapDesc desc;
				desc.type = GpuQueryType::OCCLUSION_BINARY;
				desc.query_count = minQueryCount * 2; // *2 to grow fast
				bool success = device->CreateQueryHeap(&desc, &queryHeap);
				assert(success);

				GPUBufferDesc bd;
				bd.usage = Usage::READBACK;
				bd.size = desc.query_count * sizeof(uint64_t);

				for (int i = 0; i < arraysize(queryResultBuffer); ++i)
				{
					success = device->CreateBuffer(&bd, nullptr, &queryResultBuffer[i]);
					assert(success);
					device->SetName(&queryResultBuffer[i], "Scene::queryResultBuffer");
				}

				if (device->CheckCapability(GraphicsDeviceCapability::PREDICATION))
				{
					bd.usage = Usage::DEFAULT;
					bd.misc_flags |= ResourceMiscFlag::PREDICATION;
					success = device->CreateBuffer(&bd, nullptr, &queryPredicationBuffer);
					assert(success);
					device->SetName(&queryPredicationBuffer, "Scene::queryPredicationBuffer");
				}
			}

			// Advance to next query result buffer to use (this will be the oldest one that was written)
			queryheap_idx = cpu_gpu_mapped_resource_index;

			// Clear query allocation state:
			queryAllocator.store(0);
		}

		if (dt > 0)
		{
			// Scan objects to check if lightmap rendering is requested:
			lightmap_request_allocator.store(0);
			lightmap_requests.reserve(objects.GetCount());
			wi::jobsystem::Dispatch(ctx, (uint32_t)objects.GetCount(), small_subtask_groupsize, [this](wi::jobsystem::JobArgs args) {
				ObjectComponent& object = objects[args.jobIndex];
				if (object.IsLightmapRenderRequested())
				{
					uint32_t request_index = lightmap_request_allocator.fetch_add(1);
					*(lightmap_requests.data() + request_index) = args.jobIndex;
				}
			});

			// Scan mesh subset counts and skinning data sizes to allocate GPU geometry data:
			// GGMAX 3.185: a mesh keeps its place in the geometry table (see gg_meshlet_ranges in RunObjectUpdateSystem)
			if (gg_geometry_ranges.size() != meshes.GetCount() || (gg_geometry_packed != 0 && gg_geometry_end.load() > gg_geometry_packed * 2 + 4096))
			{
				gg_geometry_ranges.clear();
				gg_geometry_ranges.resize(meshes.GetCount());
				gg_geometry_end.store(0u);
				gg_geometry_packed = 0;
			}
			else if (gg_geometry_packed == 0)
			{
				gg_geometry_packed = gg_geometry_end.load();
			}
			geometryAllocator.store(gg_geometry_end.load());
			skinningAllocator.store(0u);
			wi::jobsystem::Dispatch(ctx, (uint32_t)meshes.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {
				MeshComponent& mesh = meshes[args.jobIndex];
				GGKeptRange& gg_range = gg_geometry_ranges[args.jobIndex]; // GGMAX 3.185
				if (gg_range.count != (uint32_t)mesh.subsets.size())
				{
					gg_range.count = (uint32_t)mesh.subsets.size();
					gg_range.offset = geometryAllocator.fetch_add(gg_range.count);
					const uint32_t end = gg_range.offset + gg_range.count;
					uint32_t old = gg_geometry_end.load(std::memory_order_relaxed);
					while (old < end && !gg_geometry_end.compare_exchange_weak(old, end, std::memory_order_relaxed)) {}
				}
				mesh.geometryOffset = gg_range.offset;
				skinningAllocator.fetch_add(uint32_t(mesh.morph_targets.size() * sizeof(MorphTargetGPU)));
			});
			wi::jobsystem::Dispatch(ctx, (uint32_t)armatures.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {
				ArmatureComponent& armature = armatures[args.jobIndex];
				skinningAllocator.fetch_add(uint32_t(armature.boneCollection.size() * sizeof(ShaderTransform)));
			});

			// GGMAX 2.18: this blanket "init every instance slot for safety" pass is the largest
			// unnamed cost in Scene-S1. It writes sizeof(ShaderMeshInstance)=256 B x
			// instanceArraySize (objects + hairs + emitters) into UPLOAD memory EVERY frame —
			// ~1.87 MB on Switch Escape — and stock Wicked does it in a single jobsystem::Execute,
			// i.e. on ONE worker. UPLOAD heaps are write-combined, so this is a long serial run of
			// uncached stores. Measured context: Scene-S1 is 1.02 ms but its named systems
			// (SU-Animation 0.03 + SU-Physics 0.00 + SU-Transform 0.04) account for only 0.07 ms.
			//
			// The parallel path writes the SAME bytes to the SAME slots — it only spreads them
			// over the worker pool, so it cannot change behaviour, only wall clock. The blank
			// instance is hoisted to a function-local static (built once, thread-safe by C++11
			// magic statics) so no per-item construction is added; capturing it by reference into
			// the job would be a lifetime bug, because the enclosing `if (dt > 0)` scope ends
			// before the stage's jobsystem::Wait.
			//
			// Default OFF so this ships as an opt-in A/B first. Live knob: SET_INSTINIT 0|1.
			if (gg_instinit_parallel)
			{
				static const ShaderMeshInstance gg_inst_blank = []() {
					ShaderMeshInstance i;
					i.init();
					return i;
				}();
				wi::jobsystem::Dispatch(ctx, instanceArraySize, 1024, [this](wi::jobsystem::JobArgs args) {
					std::memcpy(instanceArrayMapped + args.jobIndex, &gg_inst_blank, sizeof(gg_inst_blank));
				});
			}
			else
			{
				wi::jobsystem::Execute(ctx, [&](wi::jobsystem::JobArgs args) {
					// Must not keep inactive instances, so init them for safety:
					ShaderMeshInstance inst;
					inst.init();
					for (uint32_t i = 0; i < instanceArraySize; ++i)
					{
						std::memcpy(instanceArrayMapped + i, &inst, sizeof(inst));
					}
				});
			}
		}

		RunCharacterUpdateSystem(ctx);

		GG_SCENE_SYS("Animation",  RunAnimationUpdateSystem(ctx));

		GG_SCENE_SYS("Physics",    wi::physics::RunPhysicsUpdateSystem(ctx, *this, dt));

		GG_SCENE_SYS("Transform",  RunTransformUpdateSystem(ctx));

		wi::jobsystem::Wait(ctx); // dependencies

		wi::profiler::EndRange(gg_range_s1); // GGMAX 1.32
		wi::profiler::gg_trace_mark("scn-s1"); // GGMAX 2.61
		auto gg_range_s2 = wi::profiler::BeginRangeCPU("Scene-S2 Hier+Mesh+Mat");

		GG_SCENE_SYS("Hierarchy", RunHierarchyUpdateSystem(ctx));

		// Lightmap requests are determined at this point, so we know if we need TLAS or not:
		if (lightmap_request_allocator.load() > 0)
		{
			SetAccelerationStructureUpdateRequested(true);
		}

		// This must be after lightmap requests were determined:
		TLAS_instancesMapped = nullptr;
		if (IsAccelerationStructureUpdateRequested() && device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
		{
			GPUBufferDesc desc;
			desc.stride = (uint32_t)device->GetTopLevelAccelerationStructureInstanceSize();
			desc.size = desc.stride * instanceArraySize * 2; // *2 to grow fast
			desc.usage = Usage::UPLOAD;
			desc.alignment = 16ull; // vulkan
			if (TLAS_instancesUpload->desc.size < desc.size)
			{
				for (int i = 0; i < arraysize(TLAS_instancesUpload); ++i)
				{
					device->CreateBuffer(&desc, nullptr, &TLAS_instancesUpload[i]);
					device->SetName(&TLAS_instancesUpload[i], "Scene::TLAS_instancesUpload");
				}
			}
			TLAS_instancesMapped = TLAS_instancesUpload[cpu_gpu_mapped_resource_index].mapped_data;

			wi::jobsystem::Execute(ctx, [&](wi::jobsystem::JobArgs args) {
				// Must not keep inactive TLAS instances, so zero them out for safety:
				std::memset(TLAS_instancesMapped, 0, TLAS_instancesUpload->desc.size);
			});
		}

		// GPU subset count allocation is ready at this point:
		geometryArraySize = geometryAllocator.load();
		geometryArraySize += hairs.GetCount();
		geometryArraySize += emitters.GetCount();
		if (impostors.GetCount() > 0)
		{
			impostorGeometryOffset = uint32_t(geometryArraySize);
			geometryArraySize += 1;
		}
		if (weathers.GetCount() > 0 && weathers[0].rain_amount > 0)
		{
			rainGeometryOffset = uint32_t(geometryArraySize);
			geometryArraySize += 1;
		}
		if (geometryUploadBuffer[0].desc.size < (geometryArraySize * sizeof(ShaderGeometry)))
		{
			GPUBufferDesc desc;
			desc.stride = sizeof(ShaderGeometry);
			desc.size = desc.stride * geometryArraySize * 2; // *2 to grow fast
			desc.bind_flags = BindFlag::SHADER_RESOURCE;
			desc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
			if (!device->CheckCapability(GraphicsDeviceCapability::CACHE_COHERENT_UMA))
			{
				// Non-UMA: separate Default usage buffer
				device->CreateBuffer(&desc, nullptr, &geometryBuffer);
				device->SetName(&geometryBuffer, "Scene::geometryBuffer");

				// Upload buffer shouldn't be used by shaders with Non-UMA:
				desc.bind_flags = BindFlag::NONE;
				desc.misc_flags = ResourceMiscFlag::NONE;
			}

			desc.usage = Usage::UPLOAD;
			for (int i = 0; i < arraysize(geometryUploadBuffer); ++i)
			{
				device->CreateBuffer(&desc, nullptr, &geometryUploadBuffer[i]);
				device->SetName(&geometryUploadBuffer[i], "Scene::geometryUploadBuffer");
			}
		}
		if (geometryBuffer.IsValid()) // GGMAX 3.185: see GGDeltaUpload
		{
			if (gg_delta_geometries.cpu.size() < geometryUploadBuffer[0].desc.size)
				gg_delta_geometries.cpu.resize(geometryUploadBuffer[0].desc.size);
			geometryArrayMapped = (ShaderGeometry*)gg_delta_geometries.cpu.data();
		}
		else
			geometryArrayMapped = (ShaderGeometry*)geometryUploadBuffer[cpu_gpu_mapped_resource_index].mapped_data;

		// Skinning data size is ready at this point:
		skinningDataSize = skinningAllocator.load();
		skinningAllocator.store(0);
		if (skinningUploadBuffer[0].desc.size < skinningDataSize)
		{
			GPUBufferDesc desc;
			desc.size = skinningDataSize * 2; // *2 to grow fast
			desc.bind_flags = BindFlag::SHADER_RESOURCE;
			desc.misc_flags = ResourceMiscFlag::BUFFER_RAW;
			if (!device->CheckCapability(GraphicsDeviceCapability::CACHE_COHERENT_UMA))
			{
				// Non-UMA: separate Default usage buffer
				device->CreateBuffer(&desc, nullptr, &skinningBuffer);
				device->SetName(&skinningBuffer, "Scene::skinningBuffer");

				// Upload buffer shouldn't be used by shaders with Non-UMA:
				desc.bind_flags = BindFlag::NONE;
				desc.misc_flags = ResourceMiscFlag::NONE;
			}

			desc.usage = Usage::UPLOAD;
			for (int i = 0; i < arraysize(skinningUploadBuffer); ++i)
			{
				device->CreateBuffer(&desc, nullptr, &skinningUploadBuffer[i]);
				device->SetName(&skinningUploadBuffer[i], "Scene::skinningUploadBuffer");
			}
		}
		skinningDataMapped = skinningUploadBuffer[cpu_gpu_mapped_resource_index].mapped_data;

		RunExpressionUpdateSystem(ctx);

		GG_SCENE_SYS("Mesh", RunMeshUpdateSystem(ctx));

		RunVideoUpdateSystem(ctx);

		GG_SCENE_SYS("Material", RunMaterialUpdateSystem(ctx));

		wi::jobsystem::Wait(ctx); // dependencies

		wi::profiler::EndRange(gg_range_s2); // GGMAX 1.32
		wi::profiler::gg_trace_mark("scn-s2"); // GGMAX 2.61
		auto gg_range_s3 = wi::profiler::BeginRangeCPU("Scene-S3 Armature+Proc");

		WaitBuildTopDownHierarchy();

		RunProceduralAnimationUpdateSystem(ctx);

		wi::physics::OverrideWehicleWheelTransforms(*this);

		RunArmatureUpdateSystem(ctx);

		RunWeatherUpdateSystem(ctx);

		wi::jobsystem::Wait(ctx); // dependencies

		wi::profiler::EndRange(gg_range_s3); // GGMAX 1.32
		wi::profiler::gg_trace_mark("scn-s3"); // GGMAX 2.61
		auto gg_range_s4 = wi::profiler::BeginRangeCPU("Scene-S4 Object+Light");

		GG_SCENE_SYS("Object", RunObjectUpdateSystem(ctx));

		RunCameraUpdateSystem(ctx);

		RunDecalUpdateSystem(ctx);

		RunProbeUpdateSystem(ctx);

		RunForceUpdateSystem(ctx);

		RunLightUpdateSystem(ctx);

		RunParticleUpdateSystem(ctx);

		RunSoundUpdateSystem(ctx);

		RunImpostorUpdateSystem(ctx);

		RunSpriteUpdateSystem(ctx);

		RunFontUpdateSystem(ctx);

		wi::jobsystem::Wait(ctx); // dependencies

		wi::profiler::EndRange(gg_range_s4); // GGMAX 1.32
		wi::profiler::gg_trace_mark("scn-s4"); // GGMAX 2.61
		auto gg_range_s5 = wi::profiler::BeginRangeCPU("Scene-S5 Tail+ShaderScene");

		// Merge parallel bounds computation (depends on object update system):
		bounds = AABB();
		for (auto& group_bound : parallel_bounds)
		{
			bounds = AABB::Merge(bounds, group_bound);
		}

		// Meshlet buffer:
		uint32_t meshletCount = meshletAllocator.load();
		if(meshletBuffer.desc.size < meshletCount * sizeof(ShaderMeshlet))
		{
			GPUBufferDesc desc;
			desc.stride = sizeof(ShaderMeshlet);
			desc.size = desc.stride * meshletCount * 2; // *2 to grow fast
			desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
			desc.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
			bool success = device->CreateBuffer(&desc, nullptr, &meshletBuffer);
			assert(success);
			device->SetName(&meshletBuffer, "meshletBuffer");
		}

		if (IsAccelerationStructureUpdateRequested())
		{
			if (device->CheckCapability(GraphicsDeviceCapability::RAYTRACING))
			{
				// Recreate top level acceleration structure if the object count changed:
				if (TLAS.desc.top_level.count < instanceArraySize)
				{
					RaytracingAccelerationStructureDesc desc;
					desc.flags = RaytracingAccelerationStructureDesc::FLAG_PREFER_FAST_BUILD;
					desc.type = RaytracingAccelerationStructureDesc::Type::TOPLEVEL;
					desc.top_level.count = (uint32_t)instanceArraySize * 2; // *2 to grow fast
					GPUBufferDesc bufdesc;
					bufdesc.misc_flags |= ResourceMiscFlag::RAY_TRACING;
					bufdesc.stride = (uint32_t)device->GetTopLevelAccelerationStructureInstanceSize();
					bufdesc.size = bufdesc.stride * desc.top_level.count;
					bool success = device->CreateBuffer(&bufdesc, nullptr, &desc.top_level.instance_buffer);
					assert(success);
					device->SetName(&desc.top_level.instance_buffer, "Scene::TLAS.instanceBuffer");
					success = device->CreateRaytracingAccelerationStructure(&desc, &TLAS);
					assert(success);
					device->SetName(&TLAS, "Scene::TLAS");
				}
			}
			else
			{
				// Software GPU BVH:
				BVH.Update(*this);
			}
		}

		// Update water ripples:
		for (size_t i = 0; i < waterRipples.size(); ++i)
		{
			auto& ripple = waterRipples[i];
			ripple.Update(dt * 60);

			// Remove inactive ripples:
			if (ripple.params.opacity <= 0 + FLT_EPSILON || ripple.params.fade >= 1 - FLT_EPSILON)
			{
				ripple = waterRipples.back();
				waterRipples.pop_back();
				i--;
			}
		}

		if (wi::renderer::GetSurfelGIEnabled())
		{
			if (!surfelgi.surfelBuffer.IsValid())
			{
				surfelgi.cleared = false;

				GPUBufferDesc buf;
				buf.stride = sizeof(Surfel);
				buf.size = buf.stride * SURFEL_CAPACITY;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				buf.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
				device->CreateBufferZeroed(&buf, &surfelgi.surfelBuffer);
				device->SetName(&surfelgi.surfelBuffer, "surfelgi.surfelBuffer");

				buf.stride = sizeof(SurfelData);
				buf.size = buf.stride * SURFEL_CAPACITY;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &surfelgi.dataBuffer);
				device->SetName(&surfelgi.dataBuffer, "surfelgi.dataBuffer");

				buf.stride = sizeof(SurfelVarianceDataPacked);
				buf.size = buf.stride * SURFEL_CAPACITY * SURFEL_MOMENT_RESOLUTION * SURFEL_MOMENT_RESOLUTION;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &surfelgi.varianceBuffer);
				device->SetName(&surfelgi.varianceBuffer, "surfelgi.varianceBuffer");

				buf.stride = sizeof(uint);
				buf.size = buf.stride * SURFEL_CAPACITY;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &surfelgi.aliveBuffer[0]);
				device->SetName(&surfelgi.aliveBuffer[0], "surfelgi.aliveBuffer[0]");
				device->CreateBufferZeroed(&buf, &surfelgi.aliveBuffer[1]);
				device->SetName(&surfelgi.aliveBuffer[1], "surfelgi.aliveBuffer[1]");

				auto fill_dead_indices = [&](void* dest) {
					uint32_t* dead_indices = (uint32_t*)dest;
					for (uint32_t i = 0; i < SURFEL_CAPACITY; ++i)
					{
						uint32_t ind = uint32_t(SURFEL_CAPACITY - 1 - i);
						std::memcpy(dead_indices + i, &ind, sizeof(ind));
					}
				};
				device->CreateBuffer2(&buf, fill_dead_indices, &surfelgi.deadBuffer);
				device->SetName(&surfelgi.deadBuffer, "surfelgi.deadBuffer");

				buf.stride = sizeof(uint);
				buf.size = SURFEL_STATS_SIZE;
				buf.misc_flags = ResourceMiscFlag::BUFFER_RAW;
				uint stats_data[] = { 0,0,SURFEL_CAPACITY,0,0,0 };
				device->CreateBuffer(&buf, &stats_data, &surfelgi.statsBuffer);
				device->SetName(&surfelgi.statsBuffer, "surfelgi.statsBuffer");

				buf.stride = sizeof(uint);
				buf.size = SURFEL_INDIRECT_SIZE;
				buf.misc_flags = ResourceMiscFlag::BUFFER_RAW | ResourceMiscFlag::INDIRECT_ARGS;
				device->CreateBufferZeroed(&buf, &surfelgi.indirectBuffer);
				device->SetName(&surfelgi.indirectBuffer, "surfelgi.indirectBuffer");

				buf.stride = sizeof(SurfelGridCell);
				buf.size = buf.stride * SURFEL_TABLE_SIZE;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &surfelgi.gridBuffer);
				device->SetName(&surfelgi.gridBuffer, "surfelgi.gridBuffer");

				buf.stride = sizeof(uint);
				buf.size = buf.stride * SURFEL_CAPACITY * 27; // each surfel can be in 3x3x3=27 cells
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &surfelgi.cellBuffer);
				device->SetName(&surfelgi.cellBuffer, "surfelgi.cellBuffer");

				buf.stride = sizeof(SurfelRayDataPacked);
				buf.size = buf.stride * SURFEL_RAY_BUDGET;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &surfelgi.rayBuffer);
				device->SetName(&surfelgi.rayBuffer, "surfelgi.rayBuffer");

				TextureDesc tex;
				tex.width = SURFEL_MOMENT_ATLAS_TEXELS;
				tex.height = SURFEL_MOMENT_ATLAS_TEXELS;
				tex.format = Format::R16G16_FLOAT;
				tex.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
				tex.layout = ResourceState::SHADER_RESOURCE_COMPUTE;
				device->CreateTexture(&tex, nullptr, &surfelgi.momentsTexture);
				device->SetName(&surfelgi.momentsTexture, "surfelgi.momentsTexture");
			}
			std::swap(surfelgi.aliveBuffer[0], surfelgi.aliveBuffer[1]);
		}
		else
		{
			surfelgi = {};
		}

		if (wi::renderer::GetDDGIEnabled())
		{
			ddgi.frame_index++;
			if (!TLAS.IsValid() && !BVH.IsValid())
			{
				ddgi.frame_index = 0;
			}
			if (!ddgi.ray_buffer.IsValid()) // Check the ray_buffer here because that is invalid with serialized DDGI data, and we can detect if dynamic resources need recreation when serialized is loaded
			{
				ddgi.frame_index = 0;

				const uint32_t probe_count = ddgi.grid_dimensions.x * ddgi.grid_dimensions.y * ddgi.grid_dimensions.z;

				GPUBufferDesc buf;
				buf.stride = sizeof(DDGIRayDataPacked);
				buf.size = buf.stride * probe_count * DDGI_MAX_RAYCOUNT;
				buf.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &ddgi.ray_buffer);
				device->SetName(&ddgi.ray_buffer, "ddgi.ray_buffer");

				buf.stride = sizeof(DDGIVarianceDataPacked);
				buf.size = buf.stride * probe_count * DDGI_COLOR_RESOLUTION * DDGI_COLOR_RESOLUTION;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				device->CreateBufferZeroed(&buf, &ddgi.variance_buffer);
				device->SetName(&ddgi.variance_buffer, "ddgi.variance_buffer");

				buf.stride = sizeof(uint8_t);
				buf.size = buf.stride * probe_count;
				buf.misc_flags = ResourceMiscFlag::NONE;
				buf.format = Format::R8_UINT;
				device->CreateBufferZeroed(&buf, &ddgi.raycount_buffer);
				device->SetName(&ddgi.raycount_buffer, "ddgi.raycount_buffer");

				buf.stride = sizeof(uint32_t);
				buf.size = buf.stride * (probe_count * DDGI_MAX_RAYCOUNT + 4); // +4: counter/indirect dispatch args
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED | ResourceMiscFlag::INDIRECT_ARGS;
				buf.format = Format::UNKNOWN;
				device->CreateBufferZeroed(&buf, &ddgi.rayallocation_buffer);
				device->SetName(&ddgi.rayallocation_buffer, "ddgi.rayallocation_buffer");

				buf.stride = sizeof(DDGIProbe);
				buf.size = buf.stride * probe_count;
				buf.misc_flags = ResourceMiscFlag::BUFFER_STRUCTURED;
				buf.format = Format::UNKNOWN;
				device->CreateBufferZeroed(&buf, &ddgi.probe_buffer);
				device->SetName(&ddgi.probe_buffer, "ddgi.probe_buffer");

				TextureDesc tex;
				tex.width = DDGI_DEPTH_TEXELS * ddgi.grid_dimensions.x * ddgi.grid_dimensions.y;
				tex.height = DDGI_DEPTH_TEXELS * ddgi.grid_dimensions.z;
				tex.format = Format::R16G16_FLOAT;
				tex.misc_flags = {};
				tex.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
				tex.layout = ResourceState::SHADER_RESOURCE;
				wi::vector<uint8_t> zerodata(ComputeTextureMemorySizeInBytes(tex));
				SubresourceData initdata;
				initdata.data_ptr = zerodata.data();
				initdata.row_pitch = tex.width * GetFormatStride(tex.format);
				device->CreateTexture(&tex, &initdata, &ddgi.depth_texture);
				device->SetName(&ddgi.depth_texture, "ddgi.depth_texture");
			}
			float3 grid_min = bounds.getMin();
			grid_min.x -= 1;
			grid_min.y -= 1;
			grid_min.z -= 1;
			float3 grid_max = bounds.getMax();
			grid_max.x += 1;
			grid_max.y += 1;
			grid_max.z += 1;
			float bounds_blend = 0.01f;
			const float area = AABB(ddgi.grid_min, ddgi.grid_max).getArea();
			if (ddgi.frame_index == 0 || area < 0.001f)
			{
				bounds_blend = 1;
			}
			ddgi.grid_min = wi::math::Lerp(ddgi.grid_min, grid_min, bounds_blend);
			ddgi.grid_max = wi::math::Lerp(ddgi.grid_max, grid_max, bounds_blend);
		}
		else if (ddgi.ray_buffer.IsValid()) // if ray_buffer is valid, it means DDGI was not from serialization, so it will be deleted when DDGI is disabled
		{
			ddgi = {};
		}

		if (wi::renderer::GetVXGIEnabled())
		{
			if(!vxgi.radiance.IsValid())
			{
				TextureDesc desc;
				desc.type = TextureDesc::Type::TEXTURE_3D;
				desc.width = vxgi.res * (6 + DIFFUSE_CONE_COUNT);
				desc.height = vxgi.res * VXGI_CLIPMAP_COUNT;
				desc.depth = vxgi.res;
				desc.mip_levels = 1;
				desc.format = Format::R16G16B16A16_FLOAT;
				desc.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
				desc.usage = Usage::DEFAULT;

				device->CreateTexture(&desc, nullptr, &vxgi.radiance);
				device->SetName(&vxgi.radiance, "vxgi.radiance");

				device->CreateTexture(&desc, nullptr, &vxgi.prev_radiance);
				device->SetName(&vxgi.prev_radiance, "vxgi.prev_radiance");

				vxgi.pre_clear = true;
			}
			if (!vxgi.render_atomic.IsValid())
			{
				TextureDesc desc;
				desc.type = TextureDesc::Type::TEXTURE_3D;
				desc.width = vxgi.res * 6;
				desc.height = vxgi.res;
				desc.depth = vxgi.res * VOXELIZATION_CHANNEL_COUNT;
				desc.mip_levels = 1;
				desc.usage = Usage::DEFAULT;
				desc.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
				desc.format = Format::R32_UINT;
				device->CreateTexture(&desc, nullptr, &vxgi.render_atomic);
				device->SetName(&vxgi.render_atomic, "vxgi.render_atomic");
			}
			if (!vxgi.sdf.IsValid())
			{
				TextureDesc desc;
				desc.type = TextureDesc::Type::TEXTURE_3D;
				desc.width = vxgi.res;
				desc.height = vxgi.res * VXGI_CLIPMAP_COUNT;
				desc.depth = vxgi.res;
				desc.mip_levels = 1;
				desc.usage = Usage::DEFAULT;
				desc.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
				desc.format = Format::R16_FLOAT;
				device->CreateTexture(&desc, nullptr, &vxgi.sdf);
				device->SetName(&vxgi.sdf, "vxgi.sdf");
				device->CreateTexture(&desc, nullptr, &vxgi.sdf_temp);
				device->SetName(&vxgi.sdf_temp, "vxgi.sdf_temp");
			}
			vxgi.clipmap_to_update = (vxgi.clipmap_to_update + 1) % VXGI_CLIPMAP_COUNT;
		}

		if (impostors.GetCount() > 0 && objects.GetCount() > 0)
		{
			impostor_ib_format = GetIndexBufferFormatRaw((uint32_t)objects.GetCount() * 4);

			if (allocated_impostor_capacity < objects.GetCount())
			{
				allocated_impostor_capacity = uint32_t(objects.GetCount() * 2); // *2 to grow fast

				GPUBufferDesc desc;
				desc.usage = Usage::DEFAULT;
				desc.bind_flags = BindFlag::INDEX_BUFFER | BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
				desc.misc_flags = ResourceMiscFlag::BUFFER_RAW | ResourceMiscFlag::TYPED_FORMAT_CASTING | ResourceMiscFlag::INDIRECT_ARGS | ResourceMiscFlag::NO_DEFAULT_DESCRIPTORS;

				const uint64_t alignment =
					device->GetMinOffsetAlignment(&desc) *
					sizeof(IndirectDrawArgsIndexedInstanced) // additional alignment
					;

				desc.size =
					AlignTo(sizeof(IndirectDrawArgsIndexedInstanced), alignment) +	// indirect args
					AlignTo(allocated_impostor_capacity * sizeof(uint) * 6, alignment) +	// indices (must overestimate here for 32-bit indices, because we create 16 bit and 32 bit descriptors)
					AlignTo(allocated_impostor_capacity * sizeof(MeshComponent::Vertex_POS32W) * 4, alignment) +	// vertices
					AlignTo(allocated_impostor_capacity * sizeof(MeshComponent::Vertex_NOR) * 4, alignment) +	// vertices
					AlignTo(allocated_impostor_capacity * sizeof(uint2), alignment)		// impostordata
				;
				device->CreateBufferZeroed(&desc, &impostorBuffer);
				device->SetName(&impostorBuffer, "impostorBuffer");

				uint64_t buffer_offset = 0ull;

				const uint32_t indirect_stride = sizeof(IndirectDrawArgsIndexedInstanced);
				buffer_offset = AlignTo(buffer_offset, alignment);
				impostor_indirect.offset = buffer_offset;
				impostor_indirect.size = sizeof(IndirectDrawArgsIndexedInstanced);
				impostor_indirect.subresource_uav = device->CreateSubresource(&impostorBuffer, SubresourceType::UAV, impostor_indirect.offset, impostor_indirect.size, nullptr, &indirect_stride);
				buffer_offset += impostor_indirect.size;

				buffer_offset = AlignTo(buffer_offset, alignment);
				Format format32 = Format::R32_UINT;
				Format format16 = Format::R16_UINT;
				impostor_ib32.offset = buffer_offset;
				impostor_ib32.size = allocated_impostor_capacity * sizeof(uint32_t) * 6;
				impostor_ib16.offset = buffer_offset;
				impostor_ib16.size = allocated_impostor_capacity * sizeof(uint16_t) * 6;
				impostor_ib32.subresource_srv = device->CreateSubresource(&impostorBuffer, SubresourceType::SRV, impostor_ib32.offset, impostor_ib32.size, &format32);
				impostor_ib32.subresource_uav = device->CreateSubresource(&impostorBuffer, SubresourceType::UAV, impostor_ib32.offset, impostor_ib32.size, &format32);
				impostor_ib32.descriptor_srv = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::SRV, impostor_ib32.subresource_srv);
				impostor_ib32.descriptor_uav = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::UAV, impostor_ib32.subresource_uav);
				buffer_offset += impostor_ib32.size;

				impostor_ib16.subresource_srv = device->CreateSubresource(&impostorBuffer, SubresourceType::SRV, impostor_ib16.offset, impostor_ib16.size, &format16);
				impostor_ib16.subresource_uav = device->CreateSubresource(&impostorBuffer, SubresourceType::UAV, impostor_ib16.offset, impostor_ib16.size, &format16);
				impostor_ib16.descriptor_srv = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::SRV, impostor_ib16.subresource_srv);
				impostor_ib16.descriptor_uav = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::UAV, impostor_ib16.subresource_uav);

				buffer_offset = AlignTo(buffer_offset, alignment);
				impostor_vb_pos.offset = buffer_offset;
				impostor_vb_pos.size = allocated_impostor_capacity * sizeof(MeshComponent::Vertex_POS32W) * 4;
				impostor_vb_pos.subresource_srv = device->CreateSubresource(&impostorBuffer, SubresourceType::SRV, impostor_vb_pos.offset, impostor_vb_pos.size, &MeshComponent::Vertex_POS32W::FORMAT);
				impostor_vb_pos.subresource_uav = device->CreateSubresource(&impostorBuffer, SubresourceType::UAV, impostor_vb_pos.offset, impostor_vb_pos.size, &MeshComponent::Vertex_POS32W::FORMAT); // can't have RGB32F format for UAV!
				impostor_vb_pos.descriptor_srv = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::SRV, impostor_vb_pos.subresource_srv);
				impostor_vb_pos.descriptor_uav = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::UAV, impostor_vb_pos.subresource_uav);
				buffer_offset += impostor_vb_pos.size;

				buffer_offset = AlignTo(buffer_offset, alignment);
				impostor_vb_nor.offset = buffer_offset;
				impostor_vb_nor.size = allocated_impostor_capacity * sizeof(MeshComponent::Vertex_NOR) * 4;
				impostor_vb_nor.subresource_srv = device->CreateSubresource(&impostorBuffer, SubresourceType::SRV, impostor_vb_nor.offset, impostor_vb_nor.size, &MeshComponent::Vertex_NOR::FORMAT);
				impostor_vb_nor.subresource_uav = device->CreateSubresource(&impostorBuffer, SubresourceType::UAV, impostor_vb_nor.offset, impostor_vb_nor.size, &MeshComponent::Vertex_NOR::FORMAT);
				impostor_vb_nor.descriptor_srv = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::SRV, impostor_vb_nor.subresource_srv);
				impostor_vb_nor.descriptor_uav = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::UAV, impostor_vb_nor.subresource_uav);
				buffer_offset += impostor_vb_nor.size;

				buffer_offset = AlignTo(buffer_offset, alignment);
				impostor_data.offset = buffer_offset;
				impostor_data.size = allocated_impostor_capacity * sizeof(uint2);
				impostor_data.subresource_srv = device->CreateSubresource(&impostorBuffer, SubresourceType::SRV, impostor_data.offset, impostor_data.size);
				impostor_data.subresource_uav = device->CreateSubresource(&impostorBuffer, SubresourceType::UAV, impostor_data.offset, impostor_data.size);
				impostor_data.descriptor_srv = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::SRV, impostor_data.subresource_srv);
				impostor_data.descriptor_uav = device->GetDescriptorIndex(&impostorBuffer, SubresourceType::UAV, impostor_data.subresource_uav);
				buffer_offset += impostor_data.size;

			}
		}

		// VXGI volume update:
		//	Note: this is using camera that the scene is associated with
		{
			VXGI::ClipMap& clipmap = vxgi.clipmaps[vxgi.clipmap_to_update];
			clipmap.voxelsize = vxgi.clipmaps[0].voxelsize * (1u << vxgi.clipmap_to_update);
			const float texelSize = clipmap.voxelsize * 2;
			XMFLOAT3 center = XMFLOAT3(std::floor(camera.Eye.x / texelSize) * texelSize, std::floor(camera.Eye.y / texelSize) * texelSize, std::floor(camera.Eye.z / texelSize) * texelSize);
			clipmap.offsetfromPrevFrame.x = int((clipmap.center.x - center.x) / texelSize);
			clipmap.offsetfromPrevFrame.y = -int((clipmap.center.y - center.y) / texelSize);
			clipmap.offsetfromPrevFrame.z = int((clipmap.center.z - center.z) / texelSize);
			clipmap.center = center;
			XMFLOAT3 extents = XMFLOAT3(vxgi.res * clipmap.voxelsize, vxgi.res * clipmap.voxelsize, vxgi.res * clipmap.voxelsize);
			if (extents.x != clipmap.extents.x || extents.y != clipmap.extents.y || extents.z != clipmap.extents.z)
			{
				vxgi.pre_clear = true;
			}
			clipmap.extents = extents;
		}

		{
			for (size_t voxelgridIndex = 0; voxelgridIndex < voxel_grids.GetCount(); ++voxelgridIndex)
			{
				wi::VoxelGrid& voxelgrid = voxel_grids[voxelgridIndex];
				Entity entity = voxel_grids.GetEntity(voxelgridIndex);

				const TransformComponent* transform = transforms.GetComponent(entity);
				if (transform != nullptr)
				{
					voxelgrid.center = transform->GetPosition();
					voxelgrid.set_voxelsize(transform->GetScale());
				}
			}
		}

		// Shader scene resources:
		if (device->CheckCapability(GraphicsDeviceCapability::CACHE_COHERENT_UMA))
		{
			shaderscene.instancebuffer = device->GetDescriptorIndex(&instanceUploadBuffer[cpu_gpu_mapped_resource_index], SubresourceType::SRV);
			shaderscene.geometrybuffer = device->GetDescriptorIndex(&geometryUploadBuffer[cpu_gpu_mapped_resource_index], SubresourceType::SRV);
			shaderscene.materialbuffer = device->GetDescriptorIndex(&materialUploadBuffer[cpu_gpu_mapped_resource_index], SubresourceType::SRV);
		}
		else
		{
			shaderscene.instancebuffer = device->GetDescriptorIndex(&instanceBuffer, SubresourceType::SRV);
			shaderscene.geometrybuffer = device->GetDescriptorIndex(&geometryBuffer, SubresourceType::SRV);
			shaderscene.materialbuffer = device->GetDescriptorIndex(&materialBuffer, SubresourceType::SRV);
		}
		shaderscene.instanceCount = (uint)instanceArraySize;
		shaderscene.geometryCount = (uint)geometryArraySize;
		shaderscene.materialCount = (uint)materialArraySize;
		shaderscene.meshletbuffer = device->GetDescriptorIndex(&meshletBuffer, SubresourceType::SRV);
		// ★★★ GGMAX 3.35c: REVERTED. 3.31b switched the streaming feedback off under Super
		// Quick, and that was wrong - it is why Lee saw "Full" texture detail look WORSE than "Half".
		//
		// GameGuru streams MIP LEVELS, and write_mipmap_feedback is how the streamer learns which
		// mips a material actually needs. Kill the feedback and a full-resolution texture never gets
		// its high mips - it sits blurred forever. "Half", by contrast, loads a SMALLER texture that
		// is fully resident, so it looks SHARPER than "Full". Exactly backwards, and from the
		// user's chair it reads as the Texture Detail dropdown being broken.
		//
		// ★ The rule: a performance mode may make things cheaper, it may not silently overrule a
		// setting the user chose. Texture Detail is the user's control over texture resolution, so
		// Super Quick does not get a private opinion about it.
		//
		// The per-pixel cost this was avoiding (a WaveActiveBitOr plus an InterlockedOr per covered
		// pixel) is real but small, and it is measured in the 3.35c ladder rather than assumed.
		shaderscene.texturestreamingbuffer = gg_feedback_write ? device->GetDescriptorIndex(&textureStreamingFeedbackBuffer, SubresourceType::UAV) : -1;
		if (weather.skyMap.IsValid())
		{
			// GGMAX BR-0026: DX11 parity for the skybox gamma. DX11 gamma-decoded a static sky only
			// when it was UNCOMPRESSED 8-bit (StaticSkyGamma 2.2 via IsFormatUnorm, a list with no BC
			// formats); a BC1/BC2/BC3/BC7_UNORM skybox was sampled raw. Stock wicked always took the
			// sRGB view, decoding those ~2.2 (6x darker at 0.2) - MoonOrbit/night/sunrise near black
			// at low Exposure. A block-compressed sky therefore uses its own view: BC*_UNORM raw (as
			// DX11), BC*_UNORM_SRGB decoded by the format, BC6H HDR unchanged (no sRGB view anyway).
			int skySubresource = weather.skyMap.GetTextureSRGBSubresource();
			if (IsFormatBlockCompressed(weather.skyMap.GetTexture().desc.format))
			{
				skySubresource = -1;
			}
			shaderscene.globalenvmap = device->GetDescriptorIndex(&weather.skyMap.GetTexture(), SubresourceType::SRV, skySubresource);
		}
		else
		{
			shaderscene.globalenvmap = -1;
		}

		if (probes.GetCount() > 0 && probes[0].texture.IsValid())
		{
			shaderscene.globalprobe = device->GetDescriptorIndex(&probes[0].texture, SubresourceType::SRV);
		}
		else if (global_dynamic_probe.texture.IsValid())
		{
			shaderscene.globalprobe = device->GetDescriptorIndex(&global_dynamic_probe.texture, SubresourceType::SRV);
		}
		else
		{
			shaderscene.globalprobe = -1;
		}

		// GGMAX 1.55: global env-probe brightness knob (see ShaderInterop ShaderScene)
		extern float gg_envprobe_brightness;
		shaderscene.gg_envprobe_brightness = gg_envprobe_brightness;

		// GGMAX 3.148: specular shine (see ShaderInterop ShaderScene)
		extern float gg_specular_shine;
		shaderscene.gg_specular_shine = (gg_specular_shine == gg_specular_shine) ? std::clamp(gg_specular_shine, 0.0f, 1.0f) : 1.0f; // NaN -> stock

		// GGMAX 2.89 (#157): env-probe parallax precision mode (see lightingHF.hlsli)
		extern int gg_probeparallax;
		extern int gg_probeonlyglobal;
		shaderscene.gg_probeparallax = gg_probeparallax;
		shaderscene.gg_probeonlyglobal = gg_probeonlyglobal;
		// (pad1 became gg_specular_shine, GGMAX 3.148; pad2 became gg_object_sway_phase, set with the wind below)

		shaderscene.impostorInstanceOffset = impostorInstanceOffset;
		shaderscene.TLAS = device->GetDescriptorIndex(&TLAS, SubresourceType::SRV);
		shaderscene.BVH_counter = device->GetDescriptorIndex(&BVH.primitiveCounterBuffer, SubresourceType::SRV);
		shaderscene.BVH_nodes = device->GetDescriptorIndex(&BVH.bvhNodeBuffer, SubresourceType::SRV);
		shaderscene.BVH_primitives = device->GetDescriptorIndex(&BVH.primitiveBuffer, SubresourceType::SRV);

		shaderscene.aabb_min = bounds.getMin();
		shaderscene.aabb_max = bounds.getMax();
		shaderscene.aabb_extents.x = abs(shaderscene.aabb_max.x - shaderscene.aabb_min.x);
		shaderscene.aabb_extents.y = abs(shaderscene.aabb_max.y - shaderscene.aabb_min.y);
		shaderscene.aabb_extents.z = abs(shaderscene.aabb_max.z - shaderscene.aabb_min.z);
		shaderscene.aabb_extents_rcp.x = 1.0f / shaderscene.aabb_extents.x;
		shaderscene.aabb_extents_rcp.y = 1.0f / shaderscene.aabb_extents.y;
		shaderscene.aabb_extents_rcp.z = 1.0f / shaderscene.aabb_extents.z;

		// GGMAX 3.181: 4th half = the largest channel of the light's own colour, before the intensity (the plain sky needs it: GG_GetSunColorRaw)
		shaderscene.weather.sun_color = wi::math::pack_half4(weather.sunColor.x, weather.sunColor.y, weather.sunColor.z, weather.gg_sun_colour_peak);
		shaderscene.weather.sun_direction = wi::math::pack_half3(weather.sunDirection);
		shaderscene.weather.most_important_light_index = weather.most_important_light_index;
		shaderscene.weather.ambient = wi::math::pack_half3(weather.ambient);
		shaderscene.weather.sky_rotation_sin = std::sin(weather.sky_rotation);
		shaderscene.weather.sky_rotation_cos = std::cos(weather.sky_rotation);
		shaderscene.weather.fog.start = weather.fogStart;
		shaderscene.weather.fog.density = weather.fogDensity;
		shaderscene.weather.fog.height_start = weather.fogHeightStart;
		shaderscene.weather.fog.height_end = weather.fogHeightEnd;
		shaderscene.weather.gg_fog_opacity = weather.gg_fog_opacity; // GGMAX 1.65
		shaderscene.weather.horizon = wi::math::pack_half3(weather.horizon);
		shaderscene.weather.zenith = wi::math::pack_half3(weather.zenith);
		shaderscene.weather.sky_exposure = weather.skyExposure;
		shaderscene.weather.wind.speed = weather.windSpeed;
		shaderscene.weather.wind.randomness = weather.windRandomness;
		shaderscene.weather.wind.wavesize = weather.windWaveSize;
		shaderscene.weather.wind.direction = weather.windDirection;
		shaderscene.weather.wind.gg_object_space_rcp = weather.gg_objectEasedSpaceRcp;  // GGMAX 3.57 / 11-05: eased gust length
		shaderscene.weather.wind.gg_object_amplitude = weather.gg_objectWindAmplitude; // GGMAX 3.57
		shaderscene.weather.gg_object_independence = weather.gg_objectEasedIndependence; // GGMAX (Lee 11-05)
		shaderscene.weather.gg_object_randomness = weather.gg_objectEasedRandomness;     // GGMAX (Lee 11-05)
		shaderscene.weather.ocean.gg_object_gust_offset_x = weather.gg_objectGustOffsetX; // GGMAX (Lee 11-05)
		shaderscene.weather.ocean.gg_object_gust_offset_z = weather.gg_objectGustOffsetZ; // GGMAX (Lee 11-05)
		shaderscene.gg_object_sway_phase = weather.gg_objectSwayPhase;                   // GGMAX (Lee 11-05)
		shaderscene.weather.atmosphere = weather.atmosphereParameters;
		shaderscene.weather.volumetric_clouds = weather.volumetricCloudParameters;
		shaderscene.weather.ocean.water_color = weather.oceanParameters.waterColor;
		shaderscene.weather.ocean.extinction_color = XMFLOAT4(1 - weather.oceanParameters.extinctionColor.x, 1 - weather.oceanParameters.extinctionColor.y, 1 - weather.oceanParameters.extinctionColor.z, 1);
		shaderscene.weather.ocean.water_height = weather.oceanParameters.waterHeight;
		shaderscene.weather.ocean.patch_size_rcp = 1.0f / weather.oceanParameters.patch_length;
		shaderscene.weather.ocean.gg_wave_top = weather.oceanParameters.waterHeight + (ocean.gg_height_bound > 0 ? ocean.gg_height_bound : 1e30f); // GGMAX 3.185
		shaderscene.weather.ocean.caustic_scale = weather.oceanParameters.caustic_scale;
		shaderscene.weather.ocean.underwater_fog_density = weather.oceanParameters.underwater_fog_density;
		shaderscene.weather.ocean.underwater_color = weather.oceanParameters.underwater_color;
		shaderscene.weather.ocean.texture_displacementmap = device->GetDescriptorIndex(ocean.getDisplacementMap(), SubresourceType::SRV);
		shaderscene.weather.ocean.texture_gradientmap = device->GetDescriptorIndex(ocean.getGradientMap(), SubresourceType::SRV);
		shaderscene.weather.stars = weather.stars;
		XMStoreFloat4(&shaderscene.weather.stars_rotation, XMQuaternionNormalize(XMQuaternionInverse(XMLoadFloat4(&weather.stars_rotation_quaternion))));
		shaderscene.weather.rain_amount = weather.rain_amount;
		shaderscene.weather.rain_length = weather.rain_length;
		shaderscene.weather.rain_speed = weather.rain_speed;
		shaderscene.weather.rain_scale = weather.rain_scale;
		shaderscene.weather.rain_splash_scale = weather.rain_splash_scale;
		shaderscene.weather.rain_color = weather.rain_color;

		shaderscene.ddgi.grid_dimensions = ddgi.grid_dimensions;
		shaderscene.ddgi.probe_count = ddgi.grid_dimensions.x * ddgi.grid_dimensions.y * ddgi.grid_dimensions.z;
		shaderscene.ddgi.probe_buffer = device->GetDescriptorIndex(&ddgi.probe_buffer, SubresourceType::SRV);
		shaderscene.ddgi.depth_texture_resolution = uint2(ddgi.depth_texture.desc.width, ddgi.depth_texture.desc.height);
		shaderscene.ddgi.depth_texture_resolution_rcp = float2(1.0f / shaderscene.ddgi.depth_texture_resolution.x, 1.0f / shaderscene.ddgi.depth_texture_resolution.y);
		shaderscene.ddgi.depth_texture = device->GetDescriptorIndex(&ddgi.depth_texture, SubresourceType::SRV);
		shaderscene.ddgi.grid_min = ddgi.grid_min;
		shaderscene.ddgi.grid_extents.x = abs(ddgi.grid_max.x - ddgi.grid_min.x);
		shaderscene.ddgi.grid_extents.y = abs(ddgi.grid_max.y - ddgi.grid_min.y);
		shaderscene.ddgi.grid_extents.z = abs(ddgi.grid_max.z - ddgi.grid_min.z);
		shaderscene.ddgi.grid_extents_rcp.x = 1.0f / shaderscene.ddgi.grid_extents.x;
		shaderscene.ddgi.grid_extents_rcp.y = 1.0f / shaderscene.ddgi.grid_extents.y;
		shaderscene.ddgi.grid_extents_rcp.z = 1.0f / shaderscene.ddgi.grid_extents.z;
		shaderscene.ddgi.smooth_backface = ddgi.smooth_backface;
		shaderscene.ddgi.cell_size.x = shaderscene.ddgi.grid_extents.x / (ddgi.grid_dimensions.x - 1);
		shaderscene.ddgi.cell_size.y = shaderscene.ddgi.grid_extents.y / (ddgi.grid_dimensions.y - 1);
		shaderscene.ddgi.cell_size.z = shaderscene.ddgi.grid_extents.z / (ddgi.grid_dimensions.z - 1);
		shaderscene.ddgi.cell_size_rcp.x = 1.0f / shaderscene.ddgi.cell_size.x;
		shaderscene.ddgi.cell_size_rcp.y = 1.0f / shaderscene.ddgi.cell_size.y;
		shaderscene.ddgi.cell_size_rcp.z = 1.0f / shaderscene.ddgi.cell_size.z;
		shaderscene.ddgi.max_distance = std::max(shaderscene.ddgi.cell_size.x, std::max(shaderscene.ddgi.cell_size.y, shaderscene.ddgi.cell_size.z)) * 1.5f;

		shaderscene.terrain.init();
		if (terrains.GetCount() > 0)
		{
			shaderscene.terrain = terrains[0].GetShaderTerrain();
		}

		shaderscene.voxelgrid.init();
		if (voxel_grids.GetCount() > 0)
		{
			VoxelGrid& voxelgrid = voxel_grids[0];
			const uint64_t required_size = voxelgrid.voxels.size() * sizeof(uint64_t);
			if (voxelgrid_gpu.desc.size < required_size)
			{
				GPUBufferDesc desc;
				desc.size = required_size;
				desc.bind_flags = BindFlag::SHADER_RESOURCE;
				desc.misc_flags = ResourceMiscFlag::BUFFER_RAW;
				device->CreateBuffer(&desc, nullptr, &voxelgrid_gpu);
				device->SetName(&voxelgrid_gpu, "voxelgrid_gpu");
			}
			shaderscene.voxelgrid.buffer = device->GetDescriptorIndex(&voxelgrid_gpu, SubresourceType::SRV);
			shaderscene.voxelgrid.resolution = voxelgrid.resolution;
			shaderscene.voxelgrid.resolution_div4 = voxelgrid.resolution_div4;
			shaderscene.voxelgrid.resolution_rcp = voxelgrid.resolution_rcp;
			shaderscene.voxelgrid.center = voxelgrid.center;
			shaderscene.voxelgrid.voxelSize = voxelgrid.voxelSize;
			shaderscene.voxelgrid.voxelSize_rcp = voxelgrid.voxelSize_rcp;
		}

		wi::profiler::EndRange(gg_range_s5); // GGMAX 1.32
		wi::profiler::gg_trace_mark("scn-s5"); // GGMAX 2.61
	}
	// GGMAX 1.85: declared here because Scene::Clear precedes the tracer below and needs it.
	std::atomic<unsigned int> gg_hairkill_clear{ 0 };   // hair components wiped by Scene::Clear

	void Scene::Clear()
	{
		// A wholesale Clear() wipes hair components without ever reaching Entity_Remove, so it
		// would be invisible to the tracer below. Count it separately - "the scene was cleared
		// under us" is a completely different bug from "someone removed our entity", and the two
		// must not be confusable.
		gg_hairkill_clear.fetch_add((unsigned int)hairs.GetCount(), std::memory_order_relaxed);

		for(auto& entry : componentLibrary.entries)
		{
			entry.second.component_manager->Clear();
		}

		TLAS = RaytracingAccelerationStructure();
		BVH.Clear();
		waterRipples.clear();

		surfelgi = {};
		ddgi = {};
		ocean = {};

		aabb_objects.clear();
		aabb_lights.clear();
		aabb_decals.clear();
		aabb_probes.clear();
		aabb_fonts.clear();

		matrix_objects.clear();
		matrix_objects_prev.clear();

		collider_count_cpu = 0;
		collider_count_gpu = 0;

		topdown_hierarchy.clear();
		gg_hier_mutation_counter.fetch_add(1, std::memory_order_relaxed); // GGMAX 1.36b
	}
	// GGMAX 2.60 diagnostic: merge cost attribution (main-thread only; the terrain generator's
	// output merges through here and produced ~490ms Scene-S1 frames). Dumped by MERGE_PROF.
	uint64_t gg_mergeprof_total_us = 0;
	uint64_t gg_mergeprof_calls = 0;
	uint64_t gg_mergeprof_max_us = 0;
	GGMergeProfEntry gg_mergeprof_entries[24] = {};
	int gg_mergeprof_entry_count = 0;

	void Scene::MergeFastInternal(Scene& other)
	{
		wi::Timer gg_t_merge; // GGMAX 2.60
		for (auto& entry : componentLibrary.entries)
		{
			if (other.componentLibrary.entries.count(entry.first) == 0)
				continue;
			wi::Timer gg_t_entry; // GGMAX 2.60: per-manager attribution
			entry.second.component_manager->Merge(*other.componentLibrary.entries[entry.first].component_manager);
			const uint64_t gg_us = uint64_t(gg_t_entry.elapsed_milliseconds() * 1000.0);
			if (gg_us > 0)
			{
				int gg_slot = -1;
				for (int i = 0; i < gg_mergeprof_entry_count; ++i)
				{
					if (entry.first == gg_mergeprof_entries[i].name) { gg_slot = i; break; }
				}
				if (gg_slot < 0 && gg_mergeprof_entry_count < 24)
				{
					gg_slot = gg_mergeprof_entry_count++;
					size_t gg_n = entry.first.size(); if (gg_n > 47) gg_n = 47;
					memcpy(gg_mergeprof_entries[gg_slot].name, entry.first.c_str(), gg_n);
					gg_mergeprof_entries[gg_slot].name[gg_n] = 0;
				}
				if (gg_slot >= 0) gg_mergeprof_entries[gg_slot].us += gg_us;
			}
		}
		const uint64_t gg_total = uint64_t(gg_t_merge.elapsed_milliseconds() * 1000.0);
		gg_mergeprof_total_us += gg_total;
		gg_mergeprof_calls++;
		if (gg_total > gg_mergeprof_max_us) gg_mergeprof_max_us = gg_total;
		gg_hier_mutation_counter.fetch_add(1, std::memory_order_relaxed); // GGMAX 1.36b: bulk hierarchy adds
	}
	void Scene::Merge(Scene& other)
	{
		MergeFastInternal(other);

		bounds = AABB::Merge(bounds, other.bounds);

		if (!ddgi.probe_buffer.IsValid() && other.ddgi.probe_buffer.IsValid())
		{
			ddgi = std::move(other.ddgi);
		}

		aabb_objects.insert(aabb_objects.end(), other.aabb_objects.begin(), other.aabb_objects.end());
		aabb_lights.insert(aabb_lights.end(), other.aabb_lights.begin(), other.aabb_lights.end());
		aabb_decals.insert(aabb_decals.end(), other.aabb_decals.begin(), other.aabb_decals.end());
		aabb_probes.insert(aabb_probes.end(), other.aabb_probes.begin(), other.aabb_probes.end());

		matrix_objects.insert(matrix_objects.end(), other.matrix_objects.begin(), other.matrix_objects.end());
		matrix_objects_prev.insert(matrix_objects_prev.end(), other.matrix_objects_prev.begin(), other.matrix_objects_prev.end());

		// Recount colliders:
		CountCPUandGPUColliders();
		const size_t size =
			sizeof(wi::primitive::AABB) * collider_count_cpu +
			sizeof(wi::primitive::AABB) * collider_count_gpu +
			sizeof(ColliderComponent) * collider_count_cpu +
			sizeof(ColliderComponent) * collider_count_gpu
		;
		// we're going to store AABB and colliders in one big array, for
		// this to work with their alignment, ColliderComponents needs
		// to be allocated first at a 32-byte aligned address, then
		// AABB, as the latter have a size multiple of 16, so if
		// collider_count_cpu and collider_count_gpu are not both odd or even,
		// we would end up at a multiple of 16.

		// First, we need to make sure our current assumptions are correct
		static_assert(sizeof(wi::primitive::AABB) % 16 == 0);
		static_assert(sizeof(ColliderComponent) % 32 == 0);
		static_assert(sizeof(void*) == sizeof(uint64_t));

		// we need to reserve 31 additional bytes for eventual padding, we don't know
		// the actual address until after we reserved the memory
		collider_deinterleaved_data.reserve(size + 31);
		ASAN_UNPOISON_MEMORY_REGION(collider_deinterleaved_data.data(), size + 31);
		uint64_t padding_needed = (32 - (uint64_t)collider_deinterleaved_data.data() % 32) % 32;
		colliders_cpu = reinterpret_cast<ColliderComponent*>(collider_deinterleaved_data.data() + padding_needed);
		colliders_gpu = colliders_cpu + collider_count_cpu;
		aabb_colliders_cpu = reinterpret_cast<wi::primitive::AABB*>(colliders_gpu + collider_count_gpu);
		aabb_colliders_gpu = aabb_colliders_cpu + collider_count_cpu;

		for (size_t i = 0; i < colliders.GetCount(); ++i)
		{
			ColliderComponent& collider = colliders[i];
			Entity entity = colliders.GetEntity(i);
			const TransformComponent* transform = transforms.GetComponent(entity);
			if (transform == nullptr)
				return;

			XMFLOAT3 scale = transform->GetScale();
			collider.sphere.radius = collider.radius * std::max(scale.x, std::max(scale.y, scale.z));
			collider.capsule.radius = collider.sphere.radius;

			XMMATRIX W = XMLoadFloat4x4(&transform->world);
			XMVECTOR offset = XMLoadFloat3(&collider.offset);
			XMVECTOR tail = XMLoadFloat3(&collider.tail);
			offset = XMVector3Transform(offset, W);
			tail = XMVector3Transform(tail, W);

			XMStoreFloat3(&collider.sphere.center, offset);
			XMVECTOR N = XMVector3Normalize(offset - tail);
			offset += N * collider.capsule.radius;
			tail -= N * collider.capsule.radius;
			XMStoreFloat3(&collider.capsule.base, offset);
			XMStoreFloat3(&collider.capsule.tip, tail);

			AABB aabb;

			switch (collider.shape)
			{
			default:
			case ColliderComponent::Shape::Sphere:
				aabb.createFromHalfWidth(collider.sphere.center, XMFLOAT3(collider.sphere.radius, collider.sphere.radius, collider.sphere.radius));
				break;
			case ColliderComponent::Shape::Capsule:
				aabb = collider.capsule.getAABB();
				break;
			case ColliderComponent::Shape::Plane:
			{
				collider.plane.origin = collider.sphere.center;
				XMVECTOR N = XMVectorSet(0, 1, 0, 0);
				N = XMVector3Normalize(XMVector3TransformNormal(N, W));
				XMStoreFloat3(&collider.plane.normal, N);

				aabb.createFromHalfWidth(XMFLOAT3(0, 0, 0), XMFLOAT3(1, 1, 1));

				XMMATRIX PLANE = XMMatrixScaling(collider.radius, 1, collider.radius);
				PLANE = PLANE * XMMatrixTranslationFromVector(XMLoadFloat3(&collider.offset));
				PLANE = PLANE * W;
				aabb = aabb.transform(PLANE);

				PLANE = XMMatrixInverse(nullptr, PLANE);
				XMStoreFloat4x4(&collider.plane.projection, PLANE);
			}
			break;
			}

			if (collider.IsCPUEnabled())
			{
				colliders_cpu[collider.cpu_index] = collider;
				aabb_colliders_cpu[collider.cpu_index] = aabb;
			}
			if (collider.IsGPUEnabled())
			{
				colliders_gpu[collider.gpu_index] = collider;
				aabb_colliders_gpu[collider.gpu_index] = aabb;
			}
		}
		collider_bvh.Build(aabb_colliders_cpu, collider_count_cpu);
	}
	Entity Scene::Instantiate(Scene& prefab, bool attached)
	{
		wi::Timer timer;

		// Duplicate prefab into tmp scene
		//	Note: we directly use componentLibrary.Serialize instead of serializing whole scene
		//	Because prefab scene's resources are already in memory, and we don't need to handle them
		//	Also other generic scene serialization can be skipped
		Scene tmp;
		wi::Archive archive;
		EntitySerializer seri;

		if (!prefab.optimized_instatiation_data.IsReadMode())
		{
			// Create optimized data
			prefab.locker.lock();
			prefab.optimized_instatiation_data.SetReadModeAndResetPos(false);
			prefab.componentLibrary.Serialize(prefab.optimized_instatiation_data, seri);
			prefab.optimized_instatiation_data.SetReadModeAndResetPos(true);
			prefab.locker.unlock();
		}

		archive = wi::Archive(prefab.optimized_instatiation_data.GetData(), prefab.optimized_instatiation_data.GetSize());

		archive.SetReadModeAndResetPos(true);
		tmp.componentLibrary.Serialize(archive, seri);

		Entity rootEntity = INVALID_ENTITY;

		if (attached)
		{
			// Create root entity
			rootEntity = CreateEntity();
			tmp.transforms.Create(rootEntity);
			tmp.layers.Create(rootEntity).layerMask = ~0;

			// Parent all unparented transforms to new root entity
			for (size_t i = 0; i < tmp.transforms.GetCount(); ++i)
			{
				Entity entity = tmp.transforms.GetEntity(i);
				if (entity != rootEntity && !tmp.hierarchy.Contains(entity))
				{
					tmp.Component_Attach(entity, rootEntity);
				}
			}

			tmp.RunHierarchyUpdateSystem(seri.ctx);
		}

		wi::jobsystem::Wait(seri.ctx); // wait for completion of component serializations background threads here

		Merge(tmp);

		wilog("Scene::Instantiate took %.2f ms", timer.elapsed_milliseconds());

		return rootEntity;
	}
	void Scene::FindAllEntities(wi::unordered_set<wi::ecs::Entity>& entities) const
	{
		for (auto& entry : componentLibrary.entries)
		{
			entities.insert(entry.second.component_manager->GetEntityArray().begin(), entry.second.component_manager->GetEntityArray().end());
		}
	}

	// GGMAX 1.85: HAIR-ENTITY DESTRUCTION TRACER.
	//
	// Merged grass creates 9 hair entities (game-side counters prove it: created=9, no early exit,
	// and the grass code's own teardown removes none) and yet Scene::hairs ends up EMPTY. Two
	// source-read theories about who kills them were already wrong, so this records the killer
	// instead of arguing about it: every removal of an entity that currently owns a hair component
	// captures _ReturnAddress(), and the recursive child path records the PARENT it was pulled down
	// with — which is the difference between "someone removed the grass" and "someone removed the
	// chunk and the grass went with it".
	struct GGHairKill { const void* ret; uint32_t entity; uint32_t parent; unsigned long long frame; unsigned int reason; };
	static GGHairKill gg_hairkill[128];
	static std::atomic<unsigned int> gg_hairkill_total{ 0 };
	static thread_local unsigned int gg_hairkill_depth = 0;
	static thread_local Entity gg_hairkill_parent = INVALID_ENTITY;
	extern std::atomic<unsigned int> gg_hairkill_clear;        // defined above Scene::Clear
	static void gg_record_hairkill(const void* ret, Entity e, Entity parent, unsigned int reason)
	{
		const unsigned int idx = gg_hairkill_total.fetch_add(1, std::memory_order_relaxed);
		if (idx < arraysize(gg_hairkill))
		{
			gg_hairkill[idx].ret = ret;
			gg_hairkill[idx].entity = (uint32_t)e;
			gg_hairkill[idx].parent = (uint32_t)parent;
			gg_hairkill[idx].frame = 0;
			gg_hairkill[idx].reason = reason;
		}
	}
	unsigned int GG_GetHairKills(const void** out_ret, unsigned int* out_entity, unsigned int* out_parent,
		unsigned int* out_reason, unsigned int* out_clearcount, unsigned int max_out)
	{
		if (out_clearcount) *out_clearcount = gg_hairkill_clear.load();
		const unsigned int n = std::min((unsigned int)gg_hairkill_total.load(), (unsigned int)arraysize(gg_hairkill));
		const unsigned int m = std::min(n, max_out);
		for (unsigned int i = 0; i < m; ++i)
		{
			if (out_ret)    out_ret[i]    = gg_hairkill[i].ret;
			if (out_entity) out_entity[i] = gg_hairkill[i].entity;
			if (out_parent) out_parent[i] = gg_hairkill[i].parent;
			if (out_reason) out_reason[i] = gg_hairkill[i].reason;
		}
		return m;
	}

	void Scene::Entity_Remove(Entity entity, bool recursive, bool keep_sorted)
	{
		// GGMAX 1.85: reason 0 = removed directly, 1 = pulled down as a recursive child.
		if (hairs.Contains(entity))
		{
			gg_record_hairkill(_ReturnAddress(), entity,
				gg_hairkill_depth > 0 ? gg_hairkill_parent : INVALID_ENTITY,
				gg_hairkill_depth > 0 ? 1u : 0u);
		}
		// GGMAX 1.36b: removing an entity that is a hierarchy entry (or a PARENT of entries)
		// mutates the hierarchy forest — invalidate the subtree snapshot. Conservative: any
		// removal while a hierarchy exists bumps (a non-hierarchy entity's removal is a no-op
		// for the walk, but the bump only costs a stock-path frame).
		if (hierarchy.GetCount() > 0)
		{
			gg_hier_mutation_counter.fetch_add(1, std::memory_order_relaxed);
		}

		if (recursive)
		{
			wi::vector<Entity> entities_to_remove;
			for (size_t i = 0; i < hierarchy.GetCount(); ++i)
			{
				const HierarchyComponent& hier = hierarchy[i];
				if (hier.parentID == entity)
				{
					Entity child = hierarchy.GetEntity(i);
					entities_to_remove.push_back(child);
				}
			}
			// GGMAX 1.85: mark the subtree walk so a hair entity killed in here is recorded with
			// the parent that dragged it down, not just "something called Entity_Remove".
			const Entity gg_prev_parent = gg_hairkill_parent;
			gg_hairkill_parent = entity;
			gg_hairkill_depth++;
			for (auto& child : entities_to_remove)
			{
				Entity_Remove(child);
			}
			gg_hairkill_depth--;
			gg_hairkill_parent = gg_prev_parent;
		}

		for (auto& entry : componentLibrary.entries)
		{
			if (keep_sorted)
			{
				entry.second.component_manager->Remove_KeepSorted(entity);
			}
			else
			{
				entry.second.component_manager->Remove(entity);
			}

			if (topdown_hierarchy.count(entity))
			{
				topdown_hierarchy.erase(entity);
			}
		}
	}
	Entity Scene::Entity_FindByName(const std::string& name, Entity ancestor)
	{
		for (size_t i = 0; i < names.GetCount(); ++i)
		{
			if (names[i] == name)
			{
				Entity entity = names.GetEntity(i);
				if (ancestor != INVALID_ENTITY && !Entity_IsDescendant(entity, ancestor))
					continue;
				return entity;
			}
		}
		return INVALID_ENTITY;
	}
	Entity Scene::Entity_Duplicate(Entity entity)
	{
		wi::Archive archive;
		EntitySerializer seri;

		// First write the root entity to staging area:
		archive.SetReadModeAndResetPos(false);
		Entity_Serialize(archive, seri, entity, EntitySerializeFlags::RECURSIVE);

		// Then deserialize root:
		archive.SetReadModeAndResetPos(true);
		Entity root = Entity_Serialize(archive, seri, INVALID_ENTITY, EntitySerializeFlags::RECURSIVE | EntitySerializeFlags::KEEP_INTERNAL_ENTITY_REFERENCES);

		return root;
	}
	bool Scene::Entity_IsDescendant(wi::ecs::Entity entity, wi::ecs::Entity ancestor) const
	{
		const HierarchyComponent* hier = hierarchy.GetComponent(entity);
		while (hier != nullptr)
		{
			if (hier->parentID == ancestor)
				return true;
			hier = hierarchy.GetComponent(hier->parentID);
		}
		return false;
	}
	Entity Scene::Entity_CreateTransform(
		const std::string& name
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		transforms.Create(entity);

		return entity;
	}
	Entity Scene::Entity_CreateMaterial(
		const std::string& name
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		materials.Create(entity);

		return entity;
	}
	Entity Scene::Entity_CreateObject(
		const std::string& name
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		layers.Create(entity);

		transforms.Create(entity);

		objects.Create(entity);

		return entity;
	}
	Entity Scene::Entity_CreateMesh(
		const std::string& name
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		meshes.Create(entity);

		return entity;
	}
	Entity Scene::Entity_CreateLight(
		const std::string& name,
		const XMFLOAT3& position,
		const XMFLOAT3& color,
		float intensity,
		float range,
		LightComponent::LightType type,
		float outerConeAngle,
		float innerConeAngle)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		layers.Create(entity);

		TransformComponent& transform = transforms.Create(entity);
		transform.Translate(position);
		transform.UpdateTransform();

		LightComponent& light = lights.Create(entity);
		light.intensity = intensity;
		light.range = range;
		light.color = color;
		light.SetType(type);
		light.outerConeAngle = outerConeAngle;
		light.innerConeAngle = innerConeAngle;

		return entity;
	}
	Entity Scene::Entity_CreateForce(
		const std::string& name,
		const XMFLOAT3& position
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		layers.Create(entity);

		TransformComponent& transform = transforms.Create(entity);
		transform.Translate(position);
		transform.UpdateTransform();

		ForceFieldComponent& force = forces.Create(entity);

		return entity;
	}
	Entity Scene::Entity_CreateEnvironmentProbe(
		const std::string& name,
		const XMFLOAT3& position
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		layers.Create(entity);

		TransformComponent& transform = transforms.Create(entity);
		transform.Translate(position);
		transform.UpdateTransform();

		probes.Create(entity);

		return entity;
	}
	Entity Scene::Entity_CreateDecal(
		const std::string& name,
		const std::string& textureName,
		const std::string& normalMapName
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		layers.Create(entity);

		transforms.Create(entity);

		decals.Create(entity);

		MaterialComponent& material = materials.Create(entity);
		material.textures[MaterialComponent::BASECOLORMAP].name = textureName;
		material.textures[MaterialComponent::NORMALMAP].name = normalMapName;
		material.CreateRenderData();

		return entity;
	}
	Entity Scene::Entity_CreateCamera(
		const std::string& name,
		float width, float height, float nearPlane, float farPlane, float fov
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		layers.Create(entity);

		transforms.Create(entity);

		CameraComponent& camera = cameras.Create(entity);
		camera.CreatePerspective(width, height, nearPlane, farPlane, fov);

		return entity;
	}
	Entity Scene::Entity_CreateEmitter(
		const std::string& name,
		const XMFLOAT3& position
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		emitters.Create(entity).count = 10;

		TransformComponent& transform = transforms.Create(entity);
		transform.Translate(position);
		transform.UpdateTransform();

		materials.Create(entity).userBlendMode = BLENDMODE_ALPHA;

		return entity;
	}
	Entity Scene::Entity_CreateHair(
		const std::string& name,
		const XMFLOAT3& position
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		hairs.Create(entity);

		TransformComponent& transform = transforms.Create(entity);
		transform.Translate(position);
		transform.UpdateTransform();

		materials.Create(entity);

		return entity;
	}
	Entity Scene::Entity_CreateSound(
		const std::string& name,
		const std::string& filename,
		const XMFLOAT3& position
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		if (!filename.empty())
		{
			SoundComponent& sound = sounds.Create(entity);
			sound.filename = filename;
			sound.soundResource = wi::resourcemanager::Load(filename);
			sound.soundinstance.SetLooped(sound.IsLooped());
			wi::audio::CreateSoundInstance(&sound.soundResource.GetSound(), &sound.soundinstance);
		}

		TransformComponent& transform = transforms.Create(entity);
		transform.Translate(position);
		transform.UpdateTransform();

		return entity;
	}
	Entity Scene::Entity_CreateVideo(
		const std::string& name,
		const std::string& filename
	)
	{
		Entity entity = CreateEntity();

		names.Create(entity) = name;

		if (!filename.empty())
		{
			VideoComponent& video = videos.Create(entity);
			video.filename = filename;
			video.videoResource = wi::resourcemanager::Load(filename);
			if (video.videoResource.IsValid())
			{
				wi::video::CreateVideoInstance(&video.videoResource.GetVideo(), &video.videoinstance);
			}
		}

		return entity;
	}
	Entity Scene::Entity_CreateCube(
		const std::string& name
	)
	{
		Entity entity = CreateEntity();

		if (!name.empty())
		{
			names.Create(entity) = name;
		}

		layers.Create(entity);

		transforms.Create(entity);

		ObjectComponent& object = objects.Create(entity);

		MeshComponent& mesh = meshes.Create(entity);

		// object references the mesh entity (there can be multiple objects referencing one mesh):
		object.meshID = entity;

		mesh.vertex_positions = {
			// -Z
			XMFLOAT3(-1,1,	-1),
			XMFLOAT3(-1,-1,	-1),
			XMFLOAT3(1,-1,	-1),
			XMFLOAT3(1,1,	-1),

			// +Z
			XMFLOAT3(-1,1,	1),
			XMFLOAT3(-1,-1,	1),
			XMFLOAT3(1,-1,	1),
			XMFLOAT3(1,1,	1),

			// -X
			XMFLOAT3(-1, -1,1),
			XMFLOAT3(-1, -1,-1),
			XMFLOAT3(-1, 1,-1),
			XMFLOAT3(-1, 1,1),

			// +X
			XMFLOAT3(1, -1,1),
			XMFLOAT3(1, -1,-1),
			XMFLOAT3(1, 1,-1),
			XMFLOAT3(1, 1,1),

			// -Y
			XMFLOAT3(-1, -1,1),
			XMFLOAT3(-1, -1,-1),
			XMFLOAT3(1, -1,-1),
			XMFLOAT3(1, -1,1),

			// +Y
			XMFLOAT3(-1, 1,1),
			XMFLOAT3(-1, 1,-1),
			XMFLOAT3(1, 1,-1),
			XMFLOAT3(1, 1,1),
		};

		mesh.vertex_normals = {
			XMFLOAT3(0,0,-1),
			XMFLOAT3(0,0,-1),
			XMFLOAT3(0,0,-1),
			XMFLOAT3(0,0,-1),

			XMFLOAT3(0,0,1),
			XMFLOAT3(0,0,1),
			XMFLOAT3(0,0,1),
			XMFLOAT3(0,0,1),

			XMFLOAT3(-1,0,0),
			XMFLOAT3(-1,0,0),
			XMFLOAT3(-1,0,0),
			XMFLOAT3(-1,0,0),

			XMFLOAT3(1,0,0),
			XMFLOAT3(1,0,0),
			XMFLOAT3(1,0,0),
			XMFLOAT3(1,0,0),

			XMFLOAT3(0,-1,0),
			XMFLOAT3(0,-1,0),
			XMFLOAT3(0,-1,0),
			XMFLOAT3(0,-1,0),

			XMFLOAT3(0,1,0),
			XMFLOAT3(0,1,0),
			XMFLOAT3(0,1,0),
			XMFLOAT3(0,1,0),
		};

		mesh.vertex_uvset_0 = {
			XMFLOAT2(0,0),
			XMFLOAT2(0,1),
			XMFLOAT2(1,1),
			XMFLOAT2(1,0),

			XMFLOAT2(0,0),
			XMFLOAT2(0,1),
			XMFLOAT2(1,1),
			XMFLOAT2(1,0),

			XMFLOAT2(0,0),
			XMFLOAT2(0,1),
			XMFLOAT2(1,1),
			XMFLOAT2(1,0),

			XMFLOAT2(0,0),
			XMFLOAT2(0,1),
			XMFLOAT2(1,1),
			XMFLOAT2(1,0),

			XMFLOAT2(0,0),
			XMFLOAT2(0,1),
			XMFLOAT2(1,1),
			XMFLOAT2(1,0),

			XMFLOAT2(0,0),
			XMFLOAT2(0,1),
			XMFLOAT2(1,1),
			XMFLOAT2(1,0),
		};

		mesh.indices = {
			0,			1,			2,			0,			2,			3,
			0 + 4,		2 + 4,		1 + 4,		0 + 4,		3 + 4,		2 + 4,		// swapped winding
			0 + 4 * 2,	1 + 4 * 2,	2 + 4 * 2,	0 + 4 * 2,	2 + 4 * 2,	3 + 4 * 2,
			0 + 4 * 3,	2 + 4 * 3,	1 + 4 * 3,	0 + 4 * 3,	3 + 4 * 3,	2 + 4 * 3,	// swapped winding
			0 + 4 * 4,	2 + 4 * 4,	1 + 4 * 4,	0 + 4 * 4,	3 + 4 * 4,	2 + 4 * 4,	// swapped winding
			0 + 4 * 5,	1 + 4 * 5,	2 + 4 * 5,	0 + 4 * 5,	2 + 4 * 5,	3 + 4 * 5,
		};

		// Subset maps a part of the mesh to a material:
		MeshComponent::MeshSubset& subset = mesh.subsets.emplace_back();
		subset.indexCount = uint32_t(mesh.indices.size());
		materials.Create(entity);
		subset.materialID = entity; // the material component is created on the same entity as the mesh component, though it is not required as it could also use a different material entity

		// vertex buffer GPU data will be packed and uploaded here:
		mesh.CreateRenderData();

		return entity;
	}
	Entity Scene::Entity_CreatePlane(
		const std::string& name
	)
	{
		Entity entity = CreateEntity();

		if (!name.empty())
		{
			names.Create(entity) = name;
		}

		layers.Create(entity);

		transforms.Create(entity);

		ObjectComponent& object = objects.Create(entity);

		MeshComponent& mesh = meshes.Create(entity);

		// object references the mesh entity (there can be multiple objects referencing one mesh):
		object.meshID = entity;

		mesh.vertex_positions = {
			// +Y
			XMFLOAT3(-1, 0,1),
			XMFLOAT3(-1, 0,-1),
			XMFLOAT3(1, 0,-1),
			XMFLOAT3(1, 0,1),
		};

		mesh.vertex_normals = {
			XMFLOAT3(0,1,0),
			XMFLOAT3(0,1,0),
			XMFLOAT3(0,1,0),
			XMFLOAT3(0,1,0),
		};

		mesh.vertex_uvset_0 = {
			XMFLOAT2(0,0),
			XMFLOAT2(0,1),
			XMFLOAT2(1,1),
			XMFLOAT2(1,0),
		};

		mesh.indices = {
			0, 1, 2, 0, 2, 3,
		};

		// Subset maps a part of the mesh to a material:
		MeshComponent::MeshSubset& subset = mesh.subsets.emplace_back();
		subset.indexCount = uint32_t(mesh.indices.size());
		materials.Create(entity);
		subset.materialID = entity; // the material component is created on the same entity as the mesh component, though it is not required as it could also use a different material entity

		// vertex buffer GPU data will be packed and uploaded here:
		mesh.CreateRenderData();

		return entity;
	}
	Entity Scene::Entity_CreateSphere(
		const std::string& name,
		float radius,
		uint32_t latitudeBands,
		uint32_t longitudeBands
	)
	{
		Entity entity = CreateEntity();

		if (!name.empty())
		{
			names.Create(entity) = name;
		}

		layers.Create(entity);

		transforms.Create(entity);

		ObjectComponent& object = objects.Create(entity);

		MeshComponent& mesh = meshes.Create(entity);

		// object references the mesh entity (there can be multiple objects referencing one mesh):
		object.meshID = entity;

		for (uint32_t latNumber = 0; latNumber <= latitudeBands; latNumber++)
		{
			float theta = float(latNumber) * XM_PI / float(latitudeBands);
			float sinTheta = sin(theta);
			float cosTheta = cos(theta);

			for (uint32_t longNumber = 0; longNumber <= longitudeBands; longNumber++)
			{
				float phi = float(longNumber) * 2 * XM_PI / float(longitudeBands);
				float sinPhi = sin(phi);
				float cosPhi = cos(phi);

				XMFLOAT3& position = mesh.vertex_positions.emplace_back();
				XMFLOAT3& normal = mesh.vertex_normals.emplace_back();
				XMFLOAT2& uv = mesh.vertex_uvset_0.emplace_back();

				normal.x = cosPhi * sinTheta;   // x
				normal.y = cosTheta;            // y
				normal.z = sinPhi * sinTheta;   // z
				uv.x = float(longNumber) / float(longitudeBands); // u
				uv.y = float(latNumber) / float(latitudeBands);   // v
				position.x = radius * normal.x;
				position.y = radius * normal.y;
				position.z = radius * normal.z;
			}
		}

		for (uint32_t latNumber = 0; latNumber < latitudeBands; latNumber++)
		{
			for (uint32_t longNumber = 0; longNumber < longitudeBands; longNumber++)
			{
				uint32_t first = (latNumber * (longitudeBands + 1)) + longNumber;
				uint32_t second = first + longitudeBands + 1;

				mesh.indices.push_back(first);
				mesh.indices.push_back(second);
				mesh.indices.push_back(first + 1);

				mesh.indices.push_back(second);
				mesh.indices.push_back(second + 1);
				mesh.indices.push_back(first + 1);
			}
		}

		// Subset maps a part of the mesh to a material:
		MeshComponent::MeshSubset& subset = mesh.subsets.emplace_back();
		subset.indexCount = uint32_t(mesh.indices.size());
		materials.Create(entity);
		subset.materialID = entity; // the material component is created on the same entity as the mesh component, though it is not required as it could also use a different material entity

		// vertex buffer GPU data will be packed and uploaded here:
		mesh.CreateRenderData();

		return entity;
	}
	Entity Scene::Entity_CreateMeshFromData(
		const std::string& name,
		size_t index_count,
		const uint32_t* indices,
		size_t vertex_count,
		const XMFLOAT3* positions
	)
	{
		Entity entity = CreateEntity();

		if (!name.empty())
		{
			names.Create(entity) = name;
		}

		layers.Create(entity);

		transforms.Create(entity);

		ObjectComponent& object = objects.Create(entity);

		MeshComponent& mesh = meshes.Create(entity);

		// object references the mesh entity (there can be multiple objects referencing one mesh):
		object.meshID = entity;

		mesh.indices.resize(index_count);
		std::memcpy(mesh.indices.data(), indices, sizeof(uint32_t) * index_count);

		mesh.vertex_positions.resize(vertex_count);
		std::memcpy(mesh.vertex_positions.data(), positions, sizeof(XMFLOAT3) * vertex_count);

		// Subset maps a part of the mesh to a material:
		MeshComponent::MeshSubset& subset = mesh.subsets.emplace_back();
		subset.indexCount = uint32_t(mesh.indices.size());
		materials.Create(entity);
		subset.materialID = entity; // the material component is created on the same entity as the mesh component, though it is not required as it could also use a different material entity

		// vertex buffer GPU data will be packed and uploaded here:
		mesh.ComputeNormals(MeshComponent::COMPUTE_NORMALS_SMOOTH_FAST); // smooth fast is used because it will keep vertex/index count, only averages face normals

		return entity;
	}

	void Scene::Component_Attach(Entity entity, Entity parent, bool child_already_in_local_space)
	{
		assert(entity != parent);

		if (hierarchy.Contains(entity))
		{
			Component_Detach(entity);
		}

		HierarchyComponent& parentcomponent = hierarchy.Create(entity);
		parentcomponent.parentID = parent;
		gg_hier_mutation_counter.fetch_add(1, std::memory_order_relaxed); // GGMAX 1.36b

		TransformComponent* transform_parent = transforms.GetComponent(parent);
		TransformComponent* transform_child = transforms.GetComponent(entity);
		if (transform_parent != nullptr && transform_child != nullptr)
		{
			if (!child_already_in_local_space)
			{
				XMMATRIX B = XMMatrixInverse(nullptr, XMLoadFloat4x4(&transform_parent->world));
				transform_child->MatrixTransform(B);
				transform_child->UpdateTransform();
			}
			transform_child->UpdateTransform_Parented(*transform_parent);
		}
	}
	void Scene::Component_Detach(Entity entity)
	{
		const HierarchyComponent* parent = hierarchy.GetComponent(entity);

		if (parent != nullptr)
		{
			TransformComponent* transform = transforms.GetComponent(entity);
			if (transform != nullptr)
			{
				transform->ApplyTransform();
			}

			LayerComponent* layer = layers.GetComponent(entity);
			if (layer != nullptr)
			{
				layer->propagationMask = ~0;
			}

			hierarchy.Remove(entity);
			gg_hier_mutation_counter.fetch_add(1, std::memory_order_relaxed); // GGMAX 1.36b
		}
	}
	void Scene::Component_DetachChildren(Entity parent)
	{
		for (size_t i = 0; i < hierarchy.GetCount(); )
		{
			if (hierarchy[i].parentID == parent)
			{
				Entity entity = hierarchy.GetEntity(i);
				Component_Detach(entity);
			}
			else
			{
				++i;
			}
		}
	}
	void Scene::Component_TransformWorldToHierarchy(wi::ecs::Entity entity)
	{
		const HierarchyComponent* hier = hierarchy.GetComponent(entity);
		if (hier == nullptr)
			return;
		const TransformComponent* transform_parent = transforms.GetComponent(hier->parentID);
		if (transform_parent == nullptr)
			return;
		TransformComponent* transform_child = transforms.GetComponent(entity);
		if (transform_child == nullptr)
			return;
		XMMATRIX B = XMMatrixInverse(nullptr, XMLoadFloat4x4(&transform_parent->world));
		XMMATRIX W = transform_child->GetWorldMatrix();
		W = W * B;
		XMStoreFloat4x4(&transform_child->world, W);
		transform_child->ApplyTransform();
	}

	void Scene::GatherChildren(Entity parent, wi::vector<Entity>& children) const
	{
		for (size_t i = 0; i < hierarchy.GetCount(); ++i)
		{
			Entity child = hierarchy.GetEntity(i);
			if (Entity_IsDescendant(child, parent))
			{
				children.push_back(child);
			}
		}
	}

	// GGMAX delta 1.29 — wire the editor "Lower Animation & LUA Speed" 30fps animation throttle.
	// The throttle logic already lived in RunAnimationUpdateSystem behind a hardcoded static=0 (unwired
	// after the old game-side GGAnimBridge was removed for being too slow, 89873913). These flags let the
	// game (MasterRenderer::Update) drive it from the checkbox, set once per frame BEFORE Scene::Update
	// runs the animation jobs. Parity uses a real per-frame counter (the old lambda-static iAnimFrames
	// incremented per-job across worker threads = racy, non-deterministic skip).
	std::atomic<uint32_t> gg_anim30fps_enabled{ 0 };  // 1 = throttle eligible armatures to ~30fps
	std::atomic<uint32_t> gg_anim30fps_frame{ 0 };    // monotonic per-frame counter for even/odd parity
	std::atomic<uint32_t> gg_anim30fps_dist2{ 0 };    // (c) squared dist threshold in scene units; 0 = throttle all, >0 = only beyond it

	// GGMAX delta 1.35 — pause animation EVALUATION for objects that were not visible in the
	// main view for N consecutive frames (frustum stamp written by UpdateVisibility). Timers
	// keep advancing (same semantics as the long-shipped IsRenderable cull just below), so
	// characters resume at the correct point in their animation the moment they re-enter view.
	// gg_anim_vis_pause_frames: 0 = off; else pause when (frame - last_visible) > N.
	// gg_anim_vis_pause_neardist2: never pause objects closer than this squared distance
	//	(protects just-behind-the-camera characters whose shadows may still be on screen).
	std::atomic<uint32_t> gg_anim_vis_pause_frames{ 0 };
	std::atomic<uint32_t> gg_anim_vis_pause_neardist2{ 0 };

	// GGMAX 3.25 - REDUCTION SCALE ("Lower Animation & LUA Speed" -> Reduction Scale slider).
	//
	// The 1.29 throttle above halves animation EVALUATION and nothing else. Lee measured
	// "Skinning and Morph" at 3-6 ms on a 6-year-old AMD card on a level where the only thing
	// animating near him was his own weapon, and ticking the throttle moved it by nothing at
	// all. Reading the code says why: wiRenderer's skinning loop walks scene->meshes and issues
	// a compute dispatch for EVERY skinned mesh in the scene, with no distance test, no
	// visibility test, and no check for whether the pose actually changed since last frame.
	//
	// So this skips both halves together, on a period that grows with distance:
	//     under 500 units  : never skipped (you would see it)
	//     at or beyond     : skipped = (scale / 10) * (distance / 500)
	// which is Lee's specification exactly - scale 50 at 500 units skips 5, at 1000 units skips
	// 10; scale 80 at 500 skips 8, at 1000 skips 16; scale 100 at 500 skips 10.
	//
	// ⚠ The step at 500 units is deliberate and is in the specification: an object at 499 units
	// is never skipped and one at 501 jumps straight to the full rate for its distance. It is
	// not smoothed here because a distant character's animation phase is not something a player
	// can track, so there is nothing to see crossing the boundary.
	//
	// THE PHASE KEY IS THE OBJECT INDEX, and that is load-bearing. The animation update and the
	// skinning dispatch are decided in two different places over two different collections; if
	// they keyed their phase off anything else (animation index here, mesh index there) they
	// would agree on the RATE but disagree on WHICH frames, and a character would be posed on
	// one frame and skinned on another - permanently one update stale, which reads as a subtle
	// judder rather than a clean lower frame rate. Keyed off the object index, both arrive at
	// the same answer for the same object on the same frame.
	std::atomic<uint32_t> gg_anim_reduction_scale{ 0 };   // 0 or 1 = off, else 2..100
	uint32_t gg_anim_reduction_skipped = 0;               // diagnostic: animations skipped last frame
	// Per-ARMATURE update decision for this frame, indexed by armature index. 1 = this armature
	// (and therefore every mesh it drives) advances this frame. Filled once at the top of
	// RunAnimationUpdateSystem and read by BOTH the animation skip below and the skinning
	// dispatch in wiRenderer - one decision, so the parts of a character cannot disagree.
	wi::vector<uint8_t> gg_anim_armature_update;
	uint32_t gg_anim_armatures_skipped = 0;   // diagnostic: armatures held this frame
	uint32_t gg_anim_groups = 0;              // GGMAX 3.93: pivot groups decided this frame
	uint32_t gg_anim_group_largest = 0;       // GGMAX 3.93: armatures in the biggest group
	std::atomic<uint32_t> gg_anim_meshes_held{ 0 };   // GGMAX 3.92, see wiScene.h
	// Armatures posed at least once since the level loaded. An armature NOT in here must be
	// updated regardless of its phase - see the long note above. Cleared by gg_ResetAnimReduction.
	// GGMAX 3.107: the value is the DEVICE FRAME of that first pose, so the fresh-streamout
	// instrument can tell "posed by a render-less update in this same frame" from "posed long ago"
	// (being IN the set says nothing - every held armature is in it by construction).
	wi::unordered_map<wi::ecs::Entity, uint64_t> gg_anim_posed_once;
	uint32_t gg_anim_forced_first_pose = 0;   // diagnostic: armatures forced this frame
	// Seconds of full-rate animation still owed after a level load or a test-game entry. While
	// this is above zero NOTHING is held. Counted down by the game, which owns the frame delta.
	float gg_anim_reduction_grace = 0.0f;
	float gg_anim_reduction_grace_seconds = 10.0f;   // Lee's number, 2026-08-27
	// How many times the grace has been re-armed. If this keeps climbing while a level is
	// simply being played, something is calling the reset repeatedly and the reduction will
	// never engage - which is indistinguishable, from the outside, from the feature being off.
	uint32_t gg_anim_reduction_resets = 0;

	void gg_ResetAnimReduction()
	{
		gg_anim_posed_once.clear();
		gg_anim_forced_first_pose = 0;
		gg_anim_reduction_grace = gg_anim_reduction_grace_seconds;
		gg_anim_reduction_resets++;
	}

	// Shared by RunAnimationUpdateSystem and the skinning dispatch. Returns the number of frames
	// between updates (1 = every frame).
	uint32_t gg_anim_reduction_period(float distance, uint32_t scale)
	{
		if (scale <= 1) return 1;
		if (distance < GG_ANIM_REDUCTION_NEAR_DIST) return 1;
		const float skipped = (float(scale) * 0.1f) * (distance / GG_ANIM_REDUCTION_NEAR_DIST);
		uint32_t period = 1u + (uint32_t)skipped;
		// Guard only. At 40,000 units (about a kilometre) and scale 100 the formula asks for 400
		// frames, which is a seven-second freeze; nothing at that range is legible either way,
		// but an unbounded period makes the behaviour hard to reason about and impossible to
		// test, so it stops here.
		if (period > 240u) period = 240u;
		return period;
	}

	// GGMAX delta 1.36: level-order hierarchy update master switch (false = stock chain walk).
	bool gg_hierarchy_levelorder = true;

	// GGMAX 2.20 (2026-08-10): SU-Hierarchy load-balance instrument.
	//
	// SU-Hierarchy is the last unexplained pole in Scene::Update (~0.6 ms after the 2.18 sparse
	// ECS fix, against SU-Transform's 0.04 ms over a comparable N with zero lookups). The live
	// hypothesis is LOAD IMBALANCE, not per-entity cost: the fast path Dispatches one job per
	// subtree ROOT at groupsize 8, so the system's wall clock is set by the LARGEST SINGLE
	// SUBTREE — every other worker finishes early and idles at the stage's Wait. A scene with a
	// few deep armature subtrees among many trivial ones would show exactly the measured shape.
	//
	// These three numbers decide it, and they cost nothing: the DFS already maintains
	// `processed` as a cycle guard, so the per-job work is one relaxed CAS loop and one
	// fetch_add at the END of each root's walk — nothing inside the hot loop.
	//	roots      : how many jobs the Dispatch actually creates
	//	maxSubtree : nodes walked by the single biggest job = the critical path
	//	visited    : total nodes walked across all jobs
	// If maxSubtree is a large fraction of visited, the system is imbalanced and the fix is to
	// split big subtrees across jobs. If maxSubtree is small and visited is large, it is genuine
	// aggregate per-entity work and the Dispatch shape is already right.
	// GGMAX 3.14: skip the per-frame topdown-hierarchy REBUILD when the hierarchy has not changed.
	// StartBuildTopDownHierarchy cleared and repopulated every bucket of topdown_hierarchy plus the
	// roots list EVERY frame - on the canyon test level that is 8,774 hash lookups and vector
	// pushes per frame to reproduce a structure that was already correct. The consumer already
	// decides whether the snapshot is usable from exactly two values (mutation stamp + count);
	// if that pair is good enough to TRUST the snapshot it is good enough to skip REBUILDING it,
	// so this adds no new correctness assumption - only the scene-pointer guard below, because
	// the snapshot state is file-scope and therefore shared between Scene instances.
	int  gg_hier_cache_snapshot = 1;   // harness SET_HIERCACHE 0|1, 1 = skip redundant rebuilds
	bool gg_hier_snapshot_valid = false;
	const void* gg_hier_snapshot_scene = nullptr;
	uint32_t gg_hier_rebuilds = 0;     // diagnostic: rebuilds actually performed
	uint32_t gg_hier_skips = 0;        // diagnostic: rebuilds skipped
	std::atomic<uint32_t> gg_hier_max_subtree{ 0 };
	std::atomic<uint32_t> gg_hier_visited{ 0 };
	uint32_t              gg_hier_root_count = 0;

	// GGMAX delta 1.41: ShaderMaterial recompose cache master switch (false = stock every-frame
	// full recompose). See RunMaterialUpdateSystem.
	bool gg_material_cache = true;

	// GGMAX BR-0025: a stopped animation may be skipped only once its pose has SETTLED. GG blends
	// each evaluation toward the sampled pose by `amount` (fAnimInterp, 0.01 when a play starts,
	// creeping toward 1 per evaluation - see the amount Lerp below). Upstream skips a stopped
	// animation whose timer has not moved, so a door stopped by the game (timer parked on its
	// last frame) was evaluated ONCE more and froze part-way: measured on the Aztec Slave Cage
	// Door with the player beside it, 0.74 deg short after "open" and 88 deg short after
	// "close", for ever. The DX11 fork evaluated every stopped animation with a non-zero timer
	// each frame, so the pose converged. Keep evaluating while amount < 0.999 (each NON-CULLED
	// evaluation raises it, so it stops by itself unless the game lowers it again - a new play /
	// transition; one that stays culled, e.g. a hidden object, stays queued as in DX11);
	// a settled animation is skipped exactly as before. Cost is bounded by DX11's, which never
	// skipped a stopped animation with a non-zero timer.
	static inline bool gg_anim_stopped_and_settled(const AnimationComponent& a)
	{
		return !a.IsPlaying() && a.last_update_time == a.timer && a.amount >= 0.999f;
	}
	// GGMAX BR-0025 review 11-13: the dependency scan also skips a stopped primary animation at timer 0 (the update
	// loop's own first gate). A lever for the harness A/B only (SET_ANIMSCANT0); true = the fix.
	bool gg_anim_scan_skip_t0 = true;

	void Scene::RunAnimationUpdateSystem(wi::jobsystem::context& ctx)
	{
		auto range = wi::profiler::BeginRangeCPU("Animations");

		// ---- GGMAX 3.93: one Reduction Scale decision per CHARACTER, for this frame ----------
		// Single-threaded and cheap, and it must happen before the jobs below read it.
		//
		// ⚠⚠ CORRECTION TO THE 3.25n NOTE THAT STOOD HERE, WHICH WAS FACTUALLY WRONG:
		// a GameGuru character is NOT several meshes sharing one armature. The GAME creates ONE
		// ARMATURE PER SKINNED MESH by construction - Guru-WickedMAX/wickedcalls_part0.cpp:922,
		// "we need one armature per 'mesh with bones' (as bone count differs for each mesh)" -
		// so a Character Creator character is SIX objects with SIX armatures: body, head, legs,
		// feet, hair, glasses. Measured on testpro2level with DUMP_SKIN: 285 skinned objects, 280
		// armatures, and 0 of 45 part-clusters sharing an armature.
		//
		// So keying the phase on the armature index put head, body, legs and feet on FOUR
		// DIFFERENT phases, and because each part's own AABB centre fed its own period they could
		// land in different PERIODS too. Lee photographed exactly that at Reduction Scale 100.
		// ★ A fix verified against the wrong premise looks like a fix: 3.25n was confirmed by eye
		// at scale 50 and by a held-armature census, and neither could see that the unit it chose
		// was not the unit a character is assembled from.
		//
		// THE GROUP KEY IS THE ARMATURE'S OWN WORLD PIVOT, and it needs NO quantisation, so there
		// is no cell seam to tune: each armature is attached to its part object
		// (Component_Attach, wickedcalls_part0.cpp:973) and all six parts of one character are
		// PLACED at the same world position - only their geometry differs, which is why their AABB
		// centres differ (head y=120, feet y=64) while their pivots do not. The engine already
		// treats that transform as the character-space origin (RunArmatureUpdateSystem, :4869).
		// Measured: 280 armatures collapse to 94 distinct pivots, every multi-part group is one
		// coherent character, and the within-character pivot span is 0.0. The tolerance below is
		// insurance against a future placement being re-derived per part - NOT rounding.
		{
			const uint32_t redScale = gg_anim_reduction_scale.load(std::memory_order_relaxed);
			const size_t armCount = armatures.GetCount();
			gg_anim_armature_update.clear();
			gg_anim_armatures_skipped = 0;
			// ⚠ During the grace window the vector is left EMPTY, which is what both consumers
			// read as "reduction off" - so animation runs at full rate AND every skinning
			// dispatch is issued. That is the point: let the level finish becoming itself first.
			if (redScale > 1 && armCount > 0 && gg_anim_reduction_grace <= 0.0f)
			{
				gg_anim_armature_update.resize(armCount, 1);
				// nearest distance of any object driven by each armature.
				wi::vector<float> nearest;
				nearest.resize(armCount, FLT_MAX);
				// How many objects drive each armature. An armature driven by MORE THAN ONE object is an
				// instanced template: its pivot is one placement while its objects are somewhere else
				// (this level parks weapon templates at 100,000 while the live copy is in the player's
				// hands). It has no single world position, so it is never grouped and keeps exactly
				// today's per-armature behaviour.
				wi::vector<uint8_t> objcount;
				objcount.resize(armCount, 0);
				const XMFLOAT3& eye = GetCamera().Eye;
				const size_t objCount = objects.GetCount();
				for (size_t oi = 0; oi < objCount; ++oi)
				{
					const ObjectComponent& obj = objects[oi];
					const MeshComponent* m = meshes.GetComponent(obj.meshID);
					if (m == nullptr || m->armatureID == wi::ecs::INVALID_ENTITY) continue;
					const size_t ai = armatures.GetIndex(m->armatureID);
					if (ai >= armCount) continue;
					if (oi >= aabb_objects.size()) continue;
					if (objcount[ai] < 255) objcount[ai]++;
					const XMFLOAT3 c = aabb_objects[oi].getCenter();
					const float dx = c.x - eye.x, dy = c.y - eye.y, dz = c.z - eye.z;
					const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
					if (d < nearest[ai]) nearest[ai] = d;
				}

				// ---- group the armatures that share a world pivot --------------------------------
				// group[] is a union-find over armature indices. An armature that cannot be grouped
				// leads itself, which IS today's behaviour.
				constexpr float GG_ANIM_GROUP_TOL = 0.25f;   // 0.006 m - insurance, see the note above
				wi::vector<uint32_t> group;
				group.resize(armCount);
				for (uint32_t gi = 0; gi < (uint32_t)armCount; ++gi) group[gi] = gi;
				wi::vector<XMFLOAT3> pivot;
				pivot.resize(armCount, XMFLOAT3(0, 0, 0));
				wi::vector<uint32_t> order;
				order.reserve(armCount);
				for (uint32_t gi = 0; gi < (uint32_t)armCount; ++gi)
				{
					if (nearest[gi] == FLT_MAX || objcount[gi] != 1) continue;
					const TransformComponent* pt = transforms.GetComponent(armatures.GetEntity(gi));
					if (pt == nullptr) continue;   // RunArmatureUpdateSystem skips these too (:4871)
					pivot[gi] = XMFLOAT3(pt->world._41, pt->world._42, pt->world._43);
					order.push_back(gi);
				}
				std::sort(order.begin(), order.end(), [&pivot](uint32_t a, uint32_t b) {
					if (pivot[a].x != pivot[b].x) return pivot[a].x < pivot[b].x;
					if (pivot[a].y != pivot[b].y) return pivot[a].y < pivot[b].y;
					return pivot[a].z < pivot[b].z;
				});
				auto gfind = [&group](uint32_t a) -> uint32_t {
					while (group[a] != a) { group[a] = group[group[a]]; a = group[a]; }
					return a;
				};
				auto gunite = [&group, &gfind](uint32_t a, uint32_t b) {
					a = gfind(a); b = gfind(b);
					if (a == b) return;
					if (a < b) group[b] = a; else group[a] = b;
				};
				// 1) runs of EXACTLY equal pivots. This is the real case and it is seam-free.
				wi::vector<uint32_t> reps;
				reps.reserve(order.size());
				for (size_t k = 0; k < order.size(); ++k)
				{
					const uint32_t ai2 = order[k];
					if (k > 0)
					{
						const uint32_t pv = order[k - 1];
						if (pivot[ai2].x == pivot[pv].x && pivot[ai2].y == pivot[pv].y && pivot[ai2].z == pivot[pv].z)
						{
							gunite(pv, ai2);
							continue;
						}
					}
					reps.push_back(ai2);
				}
				// 2) insurance only: merge DISTINCT pivots agreeing within the tolerance. Nothing in
				//    testpro2level needs this - all 39 multi-part characters are exactly equal. reps
				//    are sorted by x, so the inner loop breaks immediately in normal content.
				for (size_t a = 0; a < reps.size(); ++a)
				{
					const XMFLOAT3 pa = pivot[reps[a]];
					for (size_t b = a + 1; b < reps.size(); ++b)
					{
						const XMFLOAT3 pb = pivot[reps[b]];
						if (pb.x - pa.x > GG_ANIM_GROUP_TOL) break;
						if (std::fabs(pb.y - pa.y) <= GG_ANIM_GROUP_TOL && std::fabs(pb.z - pa.z) <= GG_ANIM_GROUP_TOL)
							gunite(reps[a], reps[b]);
					}
				}

				// ---- ONE period, ONE phase and ONE force flag per group --------------------------
				wi::vector<float> groupDist;              // MIN over the group: can only hold LESS
				wi::vector<uint32_t> groupSize;
				wi::vector<uint8_t> groupForce;           // any member unposed -> pose the character
				wi::vector<wi::ecs::Entity> groupLead;    // LOWEST ENTITY, not index - Entity_Remove is
				                                          // swap-with-last, so an index-keyed phase pops
				groupDist.resize(armCount, FLT_MAX);
				groupSize.resize(armCount, 0);
				groupForce.resize(armCount, 0);
				groupLead.resize(armCount, wi::ecs::INVALID_ENTITY);
				gg_anim_groups = 0;
				gg_anim_group_largest = 0;
				for (uint32_t gi = 0; gi < (uint32_t)armCount; ++gi)
				{
					if (nearest[gi] == FLT_MAX) continue;
					const uint32_t g = gfind(gi);
					const wi::ecs::Entity ae2 = armatures.GetEntity(gi);
					if (groupSize[g] == 0) gg_anim_groups++;
					groupSize[g]++;
					if (groupSize[g] > gg_anim_group_largest) gg_anim_group_largest = groupSize[g];
					if (nearest[gi] < groupDist[g]) groupDist[g] = nearest[gi];
					if (gg_anim_posed_once.count(ae2) == 0) groupForce[g] = 1;
					if (groupLead[g] == wi::ecs::INVALID_ENTITY || ae2 < groupLead[g]) groupLead[g] = ae2;
				}

				const uint32_t frame = gg_anim30fps_frame.load(std::memory_order_relaxed);
				gg_anim_forced_first_pose = 0;
				for (size_t ai = 0; ai < armCount; ++ai)
				{
					if (nearest[ai] == FLT_MAX) continue;   // no object drives it - leave it alone
					const wi::ecs::Entity ae = armatures.GetEntity(ai);
					const uint32_t g = gfind((uint32_t)ai);
					// ★ An armature that has never been posed has no valid bounds, and culling and
					// LOD read those bounds. Force its first pose whatever the phase says - and force
					// its whole CHARACTER with it, or one part poses a frame ahead of the rest.
					const bool posed = gg_anim_posed_once.count(ae) != 0;
					const uint32_t period = gg_anim_reduction_period(groupDist[g], redScale);
					// ⚠ The old key was `ai * 7u`, and 7 shares a factor with common periods: at
					// period 21 it reached only 3 phases, at period 7 exactly ONE - every armature in
					// that band firing on the same frame. Hash the LEADER ENTITY instead: full phase
					// coverage at every period, and the id does not move when an unrelated armature is
					// removed (Entity_Remove is swap-with-last, so indices do).
					uint64_t gh = (uint64_t)groupLead[g] * 0x9E3779B97F4A7C15ull;
					gh ^= gh >> 29;
					const bool go = groupForce[g] != 0 || (period <= 1) || (((frame + (uint32_t)gh) % period) == 0);
					gg_anim_armature_update[ai] = go ? 1 : 0;
					if (go)
					{
						if (!posed) { gg_anim_posed_once.emplace(ae, GetDevice()->GetFrameCount()); gg_anim_forced_first_pose++; }
					}
					else gg_anim_armatures_skipped++;
				}
			}
		}

		wi::jobsystem::Wait(animation_dependency_scan_workload);

		wi::jobsystem::Dispatch(ctx, (uint32_t)animation_queue_count, 1, [&](wi::jobsystem::JobArgs args) {

			//GGMAX
			static uint32_t iCulledAnimations = 0;
			// GGMAX delta 1.29: was a hardcoded static=0 (unwired). Now driven by the editor
			// "Lower Animation & LUA Speed" checkbox via the game (gg_anim30fps_* set each frame).
			const uint32_t bEnable30FpsAnimations = gg_anim30fps_enabled.load(std::memory_order_relaxed);
			static uint32_t bEnableAnimationCulling = 1;
			//static uint32_t bEnableObjectCulling = 1;

			//GGMAX
			iCulledAnimations = 0;
			// Deterministic every-other-frame parity from a real per-frame counter set by the game,
			// NOT the old lambda-static iAnimFrames (which incremented per-job across worker threads = racy).
			const uint32_t animParityFrame = gg_anim30fps_frame.load(std::memory_order_relaxed);
			const uint32_t animThrottleDist2 = gg_anim30fps_dist2.load(std::memory_order_relaxed);
			// (c) main-view camera position, read once per job for the distance gate (0 threshold = gate off).
			const XMFLOAT3 animThrottleCamEye = (animThrottleDist2 > 0) ? GetCamera().Eye : XMFLOAT3(0, 0, 0);
			// extra loop to process primary animations, before allowing secondary to 'steal' the timer value to sync child animations to primary ones
			for (int handleprimaryandsecondary = 0; handleprimaryandsecondary < 2; handleprimaryandsecondary++)
			{

				AnimationQueue& animation_queue = animation_queues[args.jobIndex];
				for (size_t animation_index = 0; animation_index < animation_queue.animations.size(); ++animation_index)
				{
					AnimationComponent& animation = *animation_queue.animations[animation_index];

					bool bCulled = false;
					bool bResetKeys = false;
					if (animation.updateonce) bResetKeys = true;
					if (bEnable30FpsAnimations && animation.updateonce == false)
					{
						// (c) distance gate: with a threshold set, keep near-camera armatures at full rate and
						// only throttle distant ones (matches DX11 intent; avoids choppy hero characters).
						bool bThrottleEligible = true;
						if (animThrottleDist2 > 0)
						{
							const size_t oi = objects.GetIndex(animation.objectIndex);
							if (oi < aabb_objects.size())
							{
								const XMFLOAT3 c = aabb_objects[oi].getCenter();
								const float ddx = c.x - animThrottleCamEye.x;
								const float ddy = c.y - animThrottleCamEye.y;
								const float ddz = c.z - animThrottleCamEye.z;
								const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
								bThrottleEligible = (d2 > (float)animThrottleDist2);
							}
							else
							{
								// GGMAX 1.61: an UNRESOLVABLE proxy must NOT throttle. The old fallback
								// ("no aabb yet -> leave eligible") permanently half-rated any character
								// whose animation objectIndex pin went stale (CC characters pin to an
								// arbitrary unordered_map mesh) — a full-screen hero character stepping
								// at 30fps reads as normal-map/texture flicker (user repro: one character
								// at a time, healed by re-select which re-pins). Fail toward full rate.
								bThrottleEligible = false;
							}
						}
						if (bThrottleEligible && ((animParityFrame + animation_index) % 2 == 0))
						{
							iCulledAnimations++;
							bCulled = true;
						}
						// GGMAX 3.25n: Reduction Scale, read from the per-ARMATURE decision made
						// once at the top of this function. Deliberately NOT recomputed here: the
						// first version keyed off the object index and the parts of one character
						// (head, body, legs are separate objects sharing one armature) advanced on
						// different frames and in different periods, which is what produced Lee's
						// flicker and a character with two heads.
						if (!bCulled && !gg_anim_armature_update.empty())
						{
							const ObjectComponent* aobj = objects.GetComponent(animation.objectIndex);
							if (aobj != nullptr)
							{
								const MeshComponent* am = meshes.GetComponent(aobj->meshID);
								if (am != nullptr && am->armatureID != wi::ecs::INVALID_ENTITY)
								{
									const size_t ai = armatures.GetIndex(am->armatureID);
									if (ai < gg_anim_armature_update.size() && gg_anim_armature_update[ai] == 0)
									{
										iCulledAnimations++;
										bCulled = true;
									}
								}
							}
						}
					}
					if (handleprimaryandsecondary == 0 && animation.useprimaryanimtimer != 0) continue;
					if (handleprimaryandsecondary == 1 && animation.useprimaryanimtimer == 0) continue;
					if (handleprimaryandsecondary == 1 && animation.useprimaryanimtimer != 0)
					{
						int iThisAnimIndexHereAndNow = -1;
						for (size_t ii = 0; ii < animations.GetCount(); ++ii)
						{
							if (animation.useprimaryanimtimer == animations[ii].primaryanimid)
							{
								iThisAnimIndexHereAndNow = ii;
								break;
							}
						}
						if (iThisAnimIndexHereAndNow != -1)
						{
							animation.timer = animations[iThisAnimIndexHereAndNow].timer;
							animation.speed = animations[iThisAnimIndexHereAndNow].speed;
							animation.amount = animations[iThisAnimIndexHereAndNow].amount;
						}
					}
					else
					{
						if ((!animation.IsPlaying() && animation.timer == 0.0f) && animation.updateonce == false) continue;
					}

					if (gg_anim_stopped_and_settled(animation)) // The timer check is for scrolling paused animation timer, it should still update anim even if not playing! (GGMAX BR-0025: and until its pose has settled)
						continue;

					// GGMAX BR-0025: remember the stamp so a CULLED frame can give it back below - otherwise a
					// stopped animation whose one remaining evaluation fell on a culled frame (30fps parity,
					// Reduction Scale, not renderable, visibility pause) never samples its final frame.
					const float gg_prev_last_update_time = animation.last_update_time;
					animation.last_update_time = animation.timer;

					//GGMAX
					if (!bCulled && animation.updateonce == false)
					{
						ObjectComponent* object = objects.GetComponent(animation.objectIndex);
						if (object)
						{
							////if (object && ((object->IsOccluded() && bEnableObjectCulling) || object->IsCulled()))
							if(bEnableAnimationCulling && !object->IsRenderable())
							{
								iCulledAnimations++;
								bCulled = true;
							}
							// GGMAX 1.35: frustum-visibility pause — the object has not passed the
							// main-view cull for N consecutive frames and is not near the camera.
							// Timer still advances below, so it resumes in sync on re-entry.
							const uint32_t visPauseFrames = gg_anim_vis_pause_frames.load(std::memory_order_relaxed);
							// GGMAX 1.35b: NEVER-STAMPED objects (gg_last_visible_frame == 0: just
							// created by streaming/spawn, or not yet through their first cull) are
							// exempt — they were born "unseen for thousands of frames" and briefly
							// snapped between paused and playing during load churn.
							if (!bCulled && visPauseFrames > 0 && object->gg_last_visible_frame != 0)
							{
								const uint32_t curFrame = (uint32_t)GetDevice()->GetFrameCount();
								if (curFrame - object->gg_last_visible_frame > visPauseFrames)
								{
									bool bPause = true;
									const uint32_t nearDist2 = gg_anim_vis_pause_neardist2.load(std::memory_order_relaxed);
									if (nearDist2 > 0)
									{
										const XMFLOAT3& camEye = GetCamera().Eye;
										const float pdx = object->center.x - camEye.x;
										const float pdy = object->center.y - camEye.y;
										const float pdz = object->center.z - camEye.z;
										if (pdx * pdx + pdy * pdy + pdz * pdz < (float)nearDist2)
											bPause = false;
									}
									if (bPause)
									{
										iCulledAnimations++;
										bCulled = true;
									}
								}
							}
							//if (bEnableObjectCulling && (object->IsOccluded() || object->IsCulled()))
							//{
							//	iCulledAnimations++;
							//	bCulled = true;
							//}
						}
					}
					if (bCulled) animation.last_update_time = gg_prev_last_update_time; // GGMAX BR-0025: not evaluated = not updated
					animation.updateonce = false;
					if (!bCulled)
					{

						for (const AnimationComponent::AnimationChannel& channel : animation.channels)
						{
							assert(channel.samplerIndex < (int)animation.samplers.size());
							const AnimationComponent::AnimationSampler& sampler = animation.samplers[channel.samplerIndex];
							const Scene* data_scene = sampler.scene == nullptr ? this : (const Scene*)sampler.scene;

							//GGMAX
							////const AnimationDataComponent* animationdata = data_scene->animation_datas.GetComponent(sampler.data);
							AnimationDataComponent* animationdata = data_scene->animation_datas.GetComponent(sampler.data);

							if (animationdata == nullptr)
								continue;
							if (animationdata->keyframe_times.empty())
								continue;

							const AnimationComponent::AnimationChannel::PathDataType path_data_type = channel.GetPathDataType();

							//GGMAX
							/* Wicked system
							float timeFirst = FLT_MAX;
							float timeLast = -FLT_MAX;
							int keyLeft = 0;
							int keyRight = 0;
							float timeLeft = -FLT_MAX;
							float timeRight = FLT_MAX;
							// search for usable keyframes:
							for (int k = 0; k < (int)animationdata->keyframe_times.size(); ++k)
							{
								const float time = animationdata->keyframe_times[k];
								if (time < timeFirst)
								{
									timeFirst = time;
								}
								if (time > timeLast)
								{
									timeLast = time;
								}
								if (time <= animation.timer && time > timeLeft)
								{
									timeLeft = time;
									keyLeft = k;
								}
								if (time >= animation.timer && time < timeRight)
								{
									timeRight = time;
									keyRight = k;
								}
							}
							if (path_data_type != AnimationComponent::AnimationChannel::PathDataType::Event)
							{
								if (animation.timer < timeFirst)
								{
									// animation beginning haven't been reached, force first keyframe:
									timeLeft = timeFirst;
									timeRight = timeFirst;
									keyLeft = 0;
									keyRight = 0;
								}
							}
							else
							{
								timeLeft = std::max(timeLeft, timeFirst);
								timeRight = std::max(timeRight, timeLast);
							}
							*/

							////GGMAX
							bool bResetKeys = false;
							if (animation.updateonce) bResetKeys = true;
							int keyLeft = 0;
							int keyRight = 0;
							if (bResetKeys) animationdata->prevKeyRight = 0;
							if (animationdata->keyframe_times.back() < animation.timer)
							{
								// Rightmost keyframe is already outside animation, so just snap to last keyframe:
								keyLeft = keyRight = (int)animationdata->keyframe_times.size() - 1;
								animationdata->prevKeyRight = 0;
							}
							else
							{
								float fAnimTimeEnd = animation.timer;
								if (animation.IsLooped())
								{
									// this endures that in a loop mode, the last rightmost frame is locked, even when the animation.timer goes beyond to do the first frame interp
									if (animation.timer > animation.end) fAnimTimeEnd = animation.end;
								}
								keyRight = animationdata->prevKeyRight;
								if (animationdata->keyframe_times[keyRight] >= fAnimTimeEnd)
									keyRight = 0;

								// Search for the right keyframe (greater/equal to anim time):
								while (animationdata->keyframe_times[keyRight++] < fAnimTimeEnd) {}
								keyRight--;

								// Left keyframe is just near right:
								keyLeft = std::max(0, keyRight - 1);
								animationdata->prevKeyRight = keyLeft;
							}
							// new mode which can replace any frame with a different animation frame (used to wipe out Bip01 rotation when turning)
							// but can be expanded to apply a second stream of animation so an object can play twi distinct animation tracks on different body parts
							if (channel.iUsePreFrame >= 10000)
							{
								if (channel.path == AnimationComponent::AnimationChannel::Path::ROTATION)
								{
									int iNewAnimFrame = channel.iUsePreFrame - 10000;
									keyLeft = iNewAnimFrame;
									keyRight = iNewAnimFrame;
								}
							}
							const float timeLeft = animationdata->keyframe_times[keyLeft];
							const float timeRight = animationdata->keyframe_times[keyRight];
							const float left = timeLeft;
							const float right = timeRight;
							////

							union Interpolator
							{
								XMFLOAT4 f4;
								XMFLOAT3 f3;
								XMFLOAT2 f2;
								float f;
							} interpolator = {};

							TransformComponent* target_transform = nullptr;
							MeshComponent* target_mesh = nullptr;
							LightComponent* target_light = nullptr;
							SoundComponent* target_sound = nullptr;
							EmittedParticleSystem* target_emitter = nullptr;
							CameraComponent* target_camera = nullptr;
							ScriptComponent* target_script = nullptr;
							MaterialComponent* target_material = nullptr;

							if (
								channel.path == AnimationComponent::AnimationChannel::Path::TRANSLATION ||
								channel.path == AnimationComponent::AnimationChannel::Path::ROTATION ||
								channel.path == AnimationComponent::AnimationChannel::Path::SCALE
								)
							{
								target_transform = transforms.GetComponent(channel.target);
								if (target_transform == nullptr)
									continue;
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::TRANSLATION:
									interpolator.f3 = target_transform->translation_local;
									break;
								case AnimationComponent::AnimationChannel::Path::ROTATION:
									interpolator.f4 = target_transform->rotation_local;
									break;
								case AnimationComponent::AnimationChannel::Path::SCALE:
									interpolator.f3 = target_transform->scale_local;
									break;
								default:
									break;
								}
							}
							else if (channel.path == AnimationComponent::AnimationChannel::Path::WEIGHTS)
							{
								target_mesh = meshes.GetComponent(channel.target);
								if (target_mesh == nullptr)
								{
									// Also try going through object's mesh reference:
									ObjectComponent* object = objects.GetComponent(channel.target);
									if (object == nullptr)
										continue;
									target_mesh = meshes.GetComponent(object->meshID);
								}
								if (target_mesh == nullptr)
									continue;
								animation.morph_weights_temp.resize(target_mesh->morph_targets.size());
							}
							else if (
								channel.path >= AnimationComponent::AnimationChannel::Path::LIGHT_COLOR &&
								channel.path < AnimationComponent::AnimationChannel::Path::_LIGHT_RANGE_END
								)
							{
								target_light = lights.GetComponent(channel.target);
								if (target_light == nullptr)
									continue;
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::LIGHT_COLOR:
									interpolator.f3 = target_light->color;
									break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_INTENSITY:
									interpolator.f = target_light->intensity;
									break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_RANGE:
									interpolator.f = target_light->range;
									break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_INNERCONE:
									interpolator.f = target_light->innerConeAngle;
									break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_OUTERCONE:
									interpolator.f = target_light->outerConeAngle;
									break;
								default:
									break;
								}
							}
							else if (
								channel.path >= AnimationComponent::AnimationChannel::Path::SOUND_PLAY &&
								channel.path < AnimationComponent::AnimationChannel::Path::_SOUND_RANGE_END
								)
							{
								target_sound = sounds.GetComponent(channel.target);
								if (target_sound == nullptr)
									continue;
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::SOUND_VOLUME:
									interpolator.f = target_sound->volume;
									break;
								default:
									break;
								}
							}
							else if (
								channel.path >= AnimationComponent::AnimationChannel::Path::EMITTER_EMITCOUNT &&
								channel.path < AnimationComponent::AnimationChannel::Path::_EMITTER_RANGE_END
								)
							{
								target_emitter = emitters.GetComponent(channel.target);
								if (target_emitter == nullptr)
									continue;
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::EMITTER_EMITCOUNT:
									interpolator.f = target_emitter->count;
									break;
								default:
									break;
								}
							}
							else if (
								channel.path >= AnimationComponent::AnimationChannel::Path::CAMERA_FOV &&
								channel.path < AnimationComponent::AnimationChannel::Path::_CAMERA_RANGE_END
								)
							{
								target_camera = cameras.GetComponent(channel.target);
								if (target_camera == nullptr)
									continue;
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::CAMERA_FOV:
									interpolator.f = target_camera->fov;
									break;
								case AnimationComponent::AnimationChannel::Path::CAMERA_FOCAL_LENGTH:
									interpolator.f = target_camera->focal_length;
									break;
								case AnimationComponent::AnimationChannel::Path::CAMERA_APERTURE_SIZE:
									interpolator.f = target_camera->aperture_size;
									break;
								case AnimationComponent::AnimationChannel::Path::CAMERA_APERTURE_SHAPE:
									interpolator.f2 = target_camera->aperture_shape;
									break;
								default:
									break;
								}
							}
							else if (
								channel.path >= AnimationComponent::AnimationChannel::Path::SCRIPT_PLAY &&
								channel.path < AnimationComponent::AnimationChannel::Path::_SCRIPT_RANGE_END
								)
							{
								target_script = scripts.GetComponent(channel.target);
								if (target_script == nullptr)
									continue;
							}
							else if (
								channel.path >= AnimationComponent::AnimationChannel::Path::MATERIAL_COLOR &&
								channel.path < AnimationComponent::AnimationChannel::Path::_MATERIAL_RANGE_END
								)
							{
								target_material = materials.GetComponent(channel.target);
								if (target_material == nullptr)
									continue;
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::MATERIAL_COLOR:
									interpolator.f4 = target_material->baseColor;
									break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_EMISSIVE:
									interpolator.f4 = target_material->emissiveColor;
									break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_ROUGHNESS:
									interpolator.f = target_material->roughness;
									break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_METALNESS:
									interpolator.f = target_material->metalness;
									break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_REFLECTANCE:
									interpolator.f = target_material->reflectance;
									break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_TEXMULADD:
									interpolator.f4 = target_material->texMulAdd;
									break;
								default:
									break;
								}
							}
							else
							{
								assert(0);
								continue;
							}

							if (path_data_type == AnimationComponent::AnimationChannel::PathDataType::Event)
							{
								// No path data, only event trigger:
								if (keyLeft == channel.next_event && animation.timer >= timeLeft)
								{
									channel.next_event++;
									switch (channel.path)
									{
									case AnimationComponent::AnimationChannel::Path::SOUND_PLAY:
										target_sound->Play();
										break;
									case AnimationComponent::AnimationChannel::Path::SOUND_STOP:
										target_sound->Stop();
										break;
									case AnimationComponent::AnimationChannel::Path::SCRIPT_PLAY:
										target_script->Play();
										break;
									case AnimationComponent::AnimationChannel::Path::SCRIPT_STOP:
										target_script->Stop();
										break;
									default:
										break;
									}
								}
							}
							else
							{
								// Path data interpolation:
								switch (sampler.mode)
								{
								default:
								case AnimationComponent::AnimationSampler::Mode::STEP:
								{
									// Nearest neighbor method:
									const int key = wi::math::InverseLerp(timeLeft, timeRight, animation.timer) > 0.5f ? keyRight : keyLeft;
									switch (path_data_type)
									{
									default:
									case AnimationComponent::AnimationChannel::PathDataType::Float:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size());
										interpolator.f = animationdata->keyframe_data[key];
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float2:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 2);
										interpolator.f2 = ((const XMFLOAT2*)animationdata->keyframe_data.data())[key];
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float3:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 3);
										interpolator.f3 = ((const XMFLOAT3*)animationdata->keyframe_data.data())[key];
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float4:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 4);
										interpolator.f4 = ((const XMFLOAT4*)animationdata->keyframe_data.data())[key];
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Weights:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * animation.morph_weights_temp.size());
										for (size_t j = 0; j < animation.morph_weights_temp.size(); ++j)
										{
											animation.morph_weights_temp[j] = animationdata->keyframe_data[key * animation.morph_weights_temp.size() + j];
										}
									}
									break;
									}
								}
								break;
								case AnimationComponent::AnimationSampler::Mode::LINEAR:
								{
									// Linear interpolation method:
									float t;
									if (keyLeft == keyRight)
									{
										t = 0;
									}
									else
									{
										t = (animation.timer - left) / (right - left);
									}
									t = saturate(t);

									switch (path_data_type)
									{
									default:
									case AnimationComponent::AnimationChannel::PathDataType::Float:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size());
										float vLeft = animationdata->keyframe_data[keyLeft];
										float vRight = animationdata->keyframe_data[keyRight];
										float vAnim = wi::math::Lerp(vLeft, vRight, t);
										interpolator.f = vAnim;
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float2:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 2);
										const XMFLOAT2* data = (const XMFLOAT2*)animationdata->keyframe_data.data();
										XMVECTOR vLeft = XMLoadFloat2(&data[keyLeft]);
										XMVECTOR vRight = XMLoadFloat2(&data[keyRight]);
										XMVECTOR vAnim = XMVectorLerp(vLeft, vRight, t);
										XMStoreFloat2(&interpolator.f2, vAnim);
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float3:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 3);
										const XMFLOAT3* data = (const XMFLOAT3*)animationdata->keyframe_data.data();
										XMVECTOR vLeft = XMLoadFloat3(&data[keyLeft]);
										XMVECTOR vRight = XMLoadFloat3(&data[keyRight]);
										XMVECTOR vAnim = XMVectorLerp(vLeft, vRight, t);
										XMStoreFloat3(&interpolator.f3, vAnim);
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float4:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 4);
										const XMFLOAT4* data = (const XMFLOAT4*)animationdata->keyframe_data.data();
										XMVECTOR vLeft = XMLoadFloat4(&data[keyLeft]);
										XMVECTOR vRight = XMLoadFloat4(&data[keyRight]);
										XMVECTOR vAnim;
										if (channel.path == AnimationComponent::AnimationChannel::Path::ROTATION)
										{
											vAnim = XMQuaternionSlerp(vLeft, vRight, t);
											vAnim = XMQuaternionNormalize(vAnim);
										}
										else
										{
											vAnim = XMVectorLerp(vLeft, vRight, t);
										}
										XMStoreFloat4(&interpolator.f4, vAnim);
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Weights:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * animation.morph_weights_temp.size());
										for (size_t j = 0; j < animation.morph_weights_temp.size(); ++j)
										{
											float vLeft = animationdata->keyframe_data[keyLeft * animation.morph_weights_temp.size() + j];
											float vRight = animationdata->keyframe_data[keyRight * animation.morph_weights_temp.size() + j];
											float vAnim = wi::math::Lerp(vLeft, vRight, t);
											animation.morph_weights_temp[j] = vAnim;
										}
									}
									break;
									}
								}
								break;
								case AnimationComponent::AnimationSampler::Mode::CUBICSPLINE:
								{
									// Cubic Spline interpolation method:
									float t;
									if (keyLeft == keyRight)
									{
										t = 0;
									}
									else
									{
										t = (animation.timer - left) / (right - left);
									}
									t = saturate(t);

									const float t2 = t * t;
									const float t3 = t2 * t;

									switch (path_data_type)
									{
									default:
									case AnimationComponent::AnimationChannel::PathDataType::Float:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size());
										float vLeft = animationdata->keyframe_data[keyLeft * 3 + 1];
										float vLeftTanOut = animationdata->keyframe_data[keyLeft * 3 + 2];
										float vRightTanIn = animationdata->keyframe_data[keyRight * 3 + 0];
										float vRight = animationdata->keyframe_data[keyRight * 3 + 1];
										float vAnim = (2 * t3 - 3 * t2 + 1) * vLeft + (t3 - 2 * t2 + t) * vLeftTanOut + (-2 * t3 + 3 * t2) * vRight + (t3 - t2) * vRightTanIn;
										interpolator.f = vAnim;
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float2:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 2 * 3);
										const XMFLOAT2* data = (const XMFLOAT2*)animationdata->keyframe_data.data();
										XMVECTOR vLeft = XMLoadFloat2(&data[keyLeft * 3 + 1]);
										XMVECTOR vLeftTanOut = dt * XMLoadFloat2(&data[keyLeft * 3 + 2]);
										XMVECTOR vRightTanIn = dt * XMLoadFloat2(&data[keyRight * 3 + 0]);
										XMVECTOR vRight = XMLoadFloat2(&data[keyRight * 3 + 1]);
										XMVECTOR vAnim = (2 * t3 - 3 * t2 + 1) * vLeft + (t3 - 2 * t2 + t) * vLeftTanOut + (-2 * t3 + 3 * t2) * vRight + (t3 - t2) * vRightTanIn;
										XMStoreFloat2(&interpolator.f2, vAnim);
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float3:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 3 * 3);
										const XMFLOAT3* data = (const XMFLOAT3*)animationdata->keyframe_data.data();
										XMVECTOR vLeft = XMLoadFloat3(&data[keyLeft * 3 + 1]);
										XMVECTOR vLeftTanOut = dt * XMLoadFloat3(&data[keyLeft * 3 + 2]);
										XMVECTOR vRightTanIn = dt * XMLoadFloat3(&data[keyRight * 3 + 0]);
										XMVECTOR vRight = XMLoadFloat3(&data[keyRight * 3 + 1]);
										XMVECTOR vAnim = (2 * t3 - 3 * t2 + 1) * vLeft + (t3 - 2 * t2 + t) * vLeftTanOut + (-2 * t3 + 3 * t2) * vRight + (t3 - t2) * vRightTanIn;
										XMStoreFloat3(&interpolator.f3, vAnim);
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Float4:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * 4 * 3);
										const XMFLOAT4* data = (const XMFLOAT4*)animationdata->keyframe_data.data();
										XMVECTOR vLeft = XMLoadFloat4(&data[keyLeft * 3 + 1]);
										XMVECTOR vLeftTanOut = dt * XMLoadFloat4(&data[keyLeft * 3 + 2]);
										XMVECTOR vRightTanIn = dt * XMLoadFloat4(&data[keyRight * 3 + 0]);
										XMVECTOR vRight = XMLoadFloat4(&data[keyRight * 3 + 1]);
										XMVECTOR vAnim = (2 * t3 - 3 * t2 + 1) * vLeft + (t3 - 2 * t2 + t) * vLeftTanOut + (-2 * t3 + 3 * t2) * vRight + (t3 - t2) * vRightTanIn;
										if (channel.path == AnimationComponent::AnimationChannel::Path::ROTATION)
										{
											vAnim = XMQuaternionNormalize(vAnim);
										}
										XMStoreFloat4(&interpolator.f4, vAnim);
									}
									break;
									case AnimationComponent::AnimationChannel::PathDataType::Weights:
									{
										assert(animationdata->keyframe_data.size() == animationdata->keyframe_times.size() * animation.morph_weights_temp.size() * 3);
										for (size_t j = 0; j < animation.morph_weights_temp.size(); ++j)
										{
											float vLeft = animationdata->keyframe_data[(keyLeft * animation.morph_weights_temp.size() + j) * 3 + 1];
											float vLeftTanOut = animationdata->keyframe_data[(keyLeft * animation.morph_weights_temp.size() + j) * 3 + 2];
											float vRightTanIn = animationdata->keyframe_data[(keyRight * animation.morph_weights_temp.size() + j) * 3 + 0];
											float vRight = animationdata->keyframe_data[(keyRight * animation.morph_weights_temp.size() + j) * 3 + 1];
											float vAnim = (2 * t3 - 3 * t2 + 1) * vLeft + (t3 - 2 * t2 + t) * vLeftTanOut + (-2 * t3 + 3 * t2) * vRight + (t3 - t2) * vRightTanIn;
											animation.morph_weights_temp[j] = vAnim;
										}
									}
									break;
									}
								}
								break;
								}
							}

							//GGMAX
							float fAmountCurveProportionalToSpeed = 0.0002f;
							if (animation.speed < 0.5f) fAmountCurveProportionalToSpeed = 0.0001f;
							if (animation.speed > 1.5f) fAmountCurveProportionalToSpeed = 0.0005f;
							animation.amount = wi::math::Lerp(animation.amount, 1, fAmountCurveProportionalToSpeed);

							// The interpolated raw values will be blended on top of component values:
							////const float t = animation.amount;
							float t = animation.amount;

							// CheckIf this channel is the root motion bone or not.
							const bool isRootBone = (animation.IsRootMotion() && animation.rootMotionBone != wi::ecs::INVALID_ENTITY && (target_transform == transforms.GetComponent(animation.rootMotionBone)));

							if (target_transform != nullptr)
							{
								target_transform->SetDirty();

								//GGMAX BR-0032: a mode-2 preframe (lip sync mouth shapes) eases from the bone's pose
								//BEFORE this frame's animation write-back - last frame's result - as DX11 did (DX11
								//sampled into a local and blended from the untouched target). Blending from the pose
								//just written below dropped that frame-to-frame memory: the mouth snapped to each shape.
								const XMFLOAT3 ggPrevScale = target_transform->scale_local;
								const XMFLOAT4 ggPrevRotation = target_transform->rotation_local;
								const XMFLOAT3 ggPrevTranslation = target_transform->translation_local;

								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::TRANSLATION:
								{
									const XMVECTOR aT = XMLoadFloat3(&target_transform->translation_local);
									XMVECTOR bT = XMLoadFloat3(&interpolator.f3);
									if (channel.retargetIndex >= 0 && channel.retargetIndex < (int)animation.retargets.size())
									{
										// Retargeting transfer from source to destination:
										const AnimationComponent::RetargetSourceData& retarget = animation.retargets[channel.retargetIndex];
										TransformComponent* source_transform = data_scene->transforms.GetComponent(retarget.source);
										if (source_transform != nullptr)
										{
											XMMATRIX dstRelativeMatrix = XMLoadFloat4x4(&retarget.dstRelativeMatrix);
											XMMATRIX srcRelativeParentMatrix = XMLoadFloat4x4(&retarget.srcRelativeParentMatrix);
											XMVECTOR S, R; // matrix decompose destinations
											TransformComponent transform = *source_transform;
											XMStoreFloat3(&transform.translation_local, bT);
											XMMATRIX localMatrix = dstRelativeMatrix * transform.GetLocalMatrix() * srcRelativeParentMatrix;
											XMMatrixDecompose(&S, &R, &bT, localMatrix);
										}
									}
									const XMVECTOR T = XMVectorLerp(aT, bT, t);
									if (!isRootBone)
									{
										// Not root motion bone.
										XMStoreFloat3(&target_transform->translation_local, T);
									}
									else
									{
										if (XMVector4Equal(animation.rootPrevTranslation, animation.INVALID_VECTOR) || animation.end < animation.prevLocTimer)
										{
											// If root motion bone.
											animation.rootPrevTranslation = T;
										}

										XMVECTOR rotation_quat = animation.rootPrevRotation;

										if (XMVector4Equal(animation.rootPrevRotation, animation.INVALID_VECTOR) || animation.end < animation.prevRotTimer)
										{
											// If root motion bone.
											rotation_quat = XMLoadFloat4(&target_transform->rotation_local);
										}

										const XMVECTOR root_trans = XMVectorSubtract(T, animation.rootPrevTranslation);
										XMVECTOR inverseQuaternion = XMQuaternionInverse(rotation_quat);
										XMVECTOR rotatedDirectionVector = XMVector3Rotate(root_trans, inverseQuaternion);

										XMMATRIX mat = XMLoadFloat4x4(&target_transform->world);
										rotatedDirectionVector = XMVector4Transform(rotatedDirectionVector, mat);

										// Store root motion offset
										XMStoreFloat3(&animation.rootTranslationOffset, rotatedDirectionVector);
										// If root motion bone.
										animation.rootPrevTranslation = T;
										animation.prevLocTimer = animation.timer;
									}
								}
								break;
								case AnimationComponent::AnimationChannel::Path::ROTATION:
								{
									const XMVECTOR aR = XMLoadFloat4(&target_transform->rotation_local);
									XMVECTOR bR = XMLoadFloat4(&interpolator.f4);
									if (channel.retargetIndex >= 0 && channel.retargetIndex < (int)animation.retargets.size())
									{
										// Retargeting transfer from source to destination:
										const AnimationComponent::RetargetSourceData& retarget = animation.retargets[channel.retargetIndex];
										TransformComponent* source_transform = data_scene->transforms.GetComponent(retarget.source);
										if (source_transform != nullptr)
										{
											XMMATRIX dstRelativeMatrix = XMLoadFloat4x4(&retarget.dstRelativeMatrix);
											XMMATRIX srcRelativeParentMatrix = XMLoadFloat4x4(&retarget.srcRelativeParentMatrix);
											XMVECTOR S, T; // matrix decompose destinations
											TransformComponent transform = *source_transform;
											XMStoreFloat4(&transform.rotation_local, bR);
											XMMATRIX localMatrix = dstRelativeMatrix * transform.GetLocalMatrix() * srcRelativeParentMatrix;
											XMMatrixDecompose(&S, &bR, &T, localMatrix);
										}
									}
									XMVECTOR R = XMQuaternionSlerp(aR, bR, t);

									//GGMAX (skinned-model corruption fix): the blend result must be a unit
									//quaternion — slerp propagates garbage inputs (a corrupted current pose or a
									//bad blend factor) instead of healing them, and a non-unit quaternion stored
									//here scales/shears the bone matrix. Guard: renormalize, or reset to identity
									//when unusable (zero/NaN/inf).
									bool ggRotSanitized = false;
									{
										const float ggRLenSq = XMVectorGetX(XMVector4LengthSq(R));
										if (!(ggRLenSq > 0.25f && ggRLenSq < 4.0f)) // NaN fails both
										{
											ggRotSanitized = true;
											if (ggRLenSq > 1e-12f && ggRLenSq < 1e12f)
												R = XMQuaternionNormalize(R);
											else
												R = XMQuaternionIdentity();
										}
									}

									if (!isRootBone)
									{
										// Not root motion bone.
										XMStoreFloat4(&target_transform->rotation_local, R);

										//GGMAX debug tripwire (parrot corruption hunt):
										//log the inputs whenever the sanitizer above had to fire.
										XMFLOAT4 ggchk = target_transform->rotation_local;
										if (ggRotSanitized)
										{
											XMFLOAT4 gga, ggb;
											XMStoreFloat4(&gga, aR);
											XMStoreFloat4(&ggb, bR);
											FILE* ggf = gg_anim_garbage_file ? fopen(wi::helper::GetDiagnosticPath("anim_garbage.txt").c_str(), "a") : nullptr;
											if (ggf)
											{
												fprintf(ggf, "ANIMROT tgt=%u out=(%g,%g,%g,%g) aR=(%g,%g,%g,%g) bR=(%g,%g,%g,%g) t=%g keyL=%d keyR=%d "
													"dataEnt=%u keys=%d dsize=%d timer=%g start=%g end=%g spd=%g playing=%d looped=%d prevKR=%d retarget=%d\n",
													(unsigned)channel.target,
													ggchk.x, ggchk.y, ggchk.z, ggchk.w,
													gga.x, gga.y, gga.z, gga.w,
													ggb.x, ggb.y, ggb.z, ggb.w,
													t, keyLeft, keyRight,
													(unsigned)sampler.data,
													(int)animationdata->keyframe_times.size(), (int)animationdata->keyframe_data.size(),
													animation.timer, animation.start, animation.end, animation.speed,
													animation.IsPlaying() ? 1 : 0, animation.IsLooped() ? 1 : 0,
													animationdata->prevKeyRight, (int)channel.retargetIndex);
												fclose(ggf);
											}
										}
									}
									else
									{
										if (XMVector4Equal(animation.rootPrevRotation, animation.INVALID_VECTOR) || animation.end < animation.prevRotTimer)
										{
											// If root motion bone.
											animation.rootPrevRotation = R;
										}

										// Assuming q1 and q2 are the two quaternions you want to subtract
										// // Let's say you want to find the relative rotation from q1 to q2
										XMMATRIX mat1 = XMMatrixRotationQuaternion(animation.rootPrevRotation);
										XMMATRIX mat2 = XMMatrixRotationQuaternion(R);
										// Compute the relative rotation matrix by multiplying the inverse of the first rotation
										// by the second rotation
										XMMATRIX relativeRotationMatrix = XMMatrixMultiply(XMMatrixTranspose(mat1), mat2);
										// Extract the quaternion representing the relative rotation
										XMVECTOR relativeRotationQuaternion = XMQuaternionRotationMatrix(relativeRotationMatrix);

										// Store root motion offset
										XMStoreFloat4(&animation.rootRotationOffset, relativeRotationQuaternion);
										// Swap Y and Z Axis for Unknown reason
										const float Y = animation.rootRotationOffset.y;
										animation.rootRotationOffset.y = animation.rootRotationOffset.z;
										animation.rootRotationOffset.z = Y;

										// If root motion bone.
										animation.rootPrevRotation = R;
										animation.prevRotTimer = animation.timer;
									}

								}
								break;
								case AnimationComponent::AnimationChannel::Path::SCALE:
								{
									const XMVECTOR aS = XMLoadFloat3(&target_transform->scale_local);
									XMVECTOR bS = XMLoadFloat3(&interpolator.f3);
									if (channel.retargetIndex >= 0 && channel.retargetIndex < (int)animation.retargets.size())
									{
										// Retargeting transfer from source to destination:
										const AnimationComponent::RetargetSourceData& retarget = animation.retargets[channel.retargetIndex];
										TransformComponent* source_transform = data_scene->transforms.GetComponent(retarget.source);
										if (source_transform != nullptr)
										{
											XMMATRIX dstRelativeMatrix = XMLoadFloat4x4(&retarget.dstRelativeMatrix);
											XMMATRIX srcRelativeParentMatrix = XMLoadFloat4x4(&retarget.srcRelativeParentMatrix);
											XMVECTOR R, T; // matrix decompose destinations
											TransformComponent transform = *source_transform;
											XMStoreFloat3(&transform.scale_local, bS);
											XMMATRIX localMatrix = dstRelativeMatrix * transform.GetLocalMatrix() * srcRelativeParentMatrix;
											XMMatrixDecompose(&bS, &R, &T, localMatrix);
										}
									}
									const XMVECTOR S = XMVectorLerp(aS, bS, t);
									XMStoreFloat3(&target_transform->scale_local, S);
								}
								break;
								default:
									break;
								}

								//GGMAX
								TransformComponent transform = *target_transform;
								if (channel.iUsePreFrame == 1)
								{
									// merge preframe with current frame
									switch (channel.path)
									{
									case AnimationComponent::AnimationChannel::Path::TRANSLATION:
									{
										XMVECTOR preframeT = channel.vPreFrameTranslation;
										XMVECTOR currentT = XMLoadFloat3(&transform.translation_local);
										XMVECTOR resultT = XMVectorAdd(preframeT, currentT); //?hmm
										XMStoreFloat3(&transform.translation_local, resultT);
										break;
									}
									case AnimationComponent::AnimationChannel::Path::ROTATION:
									{
										XMVECTOR preframeR = channel.qPreFrameRotation;
										XMVECTOR currentR = XMLoadFloat4(&transform.rotation_local);
										XMVECTOR resultR = XMQuaternionMultiply(preframeR, currentR);
										XMStoreFloat4(&transform.rotation_local, resultR);
										break;
									}
									case AnimationComponent::AnimationChannel::Path::SCALE:
									{
										XMVECTOR preframeS = channel.vPreFrameScale;
										XMVECTOR currentS = XMLoadFloat3(&transform.scale_local);
										XMVECTOR resultS = XMVectorMultiply(preframeS, currentS);
										XMStoreFloat3(&transform.scale_local, resultS);
										break;
									}
									}
								}
								if (channel.iUsePreFrame == 2)
								{
									// entirely replace frame with preframe
									switch (channel.path)
									{
									case AnimationComponent::AnimationChannel::Path::TRANSLATION:
									{
										XMVECTOR preframeT = channel.vPreFrameTranslation;
										XMStoreFloat3(&transform.translation_local, preframeT);
										break;
									}
									case AnimationComponent::AnimationChannel::Path::ROTATION:
									{
										XMVECTOR preframeR = channel.qPreFrameRotation;
										XMStoreFloat4(&transform.rotation_local, preframeR);
										break;
									}
									case AnimationComponent::AnimationChannel::Path::SCALE:
									{
										XMVECTOR preframeS = channel.vPreFrameScale;
										XMStoreFloat3(&transform.scale_local, preframeS);
										break;
									}
									}

									// use fSmoothAmount to introduce this frame smoothly into current frame
									t = channel.fSmoothAmount;
								}
								if (channel.iUsePreFrame == 3)
								{
									if (channel.path == AnimationComponent::AnimationChannel::Path::TRANSLATION)
									{
										float fRetainYPos = transform.translation_local.y;
										XMVECTOR preframeT = channel.vPreFrameTranslation;
										XMStoreFloat3(&transform.translation_local, preframeT);
										transform.translation_local.y = fRetainYPos;
									}
									if (channel.path == AnimationComponent::AnimationChannel::Path::ROTATION)
									{
										XMVECTOR preframeT = channel.qPreFrameRotation;
										XMStoreFloat4(&transform.rotation_local, preframeT);
									}
								}
								const bool ggFromPrev = (channel.iUsePreFrame == 2) && gg_preframe2_fromprev != 0;   // BR-0032
								const XMVECTOR aS = XMLoadFloat3(ggFromPrev ? &ggPrevScale : &target_transform->scale_local);
								const XMVECTOR aR = XMLoadFloat4(ggFromPrev ? &ggPrevRotation : &target_transform->rotation_local);
								const XMVECTOR aT = XMLoadFloat3(ggFromPrev ? &ggPrevTranslation : &target_transform->translation_local);
								const XMVECTOR bS = XMLoadFloat3(&transform.scale_local);
								const XMVECTOR bR = XMLoadFloat4(&transform.rotation_local);
								const XMVECTOR bT = XMLoadFloat3(&transform.translation_local);
								const XMVECTOR S = XMVectorLerp(aS, bS, t);
								XMVECTOR R = XMQuaternionSlerp(aR, bR, t);
								const XMVECTOR T = XMVectorLerp(aT, bT, t);

								//GGMAX (skinned-model corruption fix): same unit-quaternion guard as the
								//first write-back site above — see comment there.
								bool ggRotSanitized2 = false;
								{
									const float ggRLenSq2 = XMVectorGetX(XMVector4LengthSq(R));
									if (!(ggRLenSq2 > 0.25f && ggRLenSq2 < 4.0f)) // NaN fails both
									{
										ggRotSanitized2 = true;
										if (ggRLenSq2 > 1e-12f && ggRLenSq2 < 1e12f)
											R = XMQuaternionNormalize(R);
										else
											R = XMQuaternionIdentity();
									}
								}

								XMStoreFloat3(&target_transform->scale_local, S);
								XMStoreFloat4(&target_transform->rotation_local, R);
								XMStoreFloat3(&target_transform->translation_local, T);

								//GGMAX debug tripwire (parrot corruption hunt):
								//log the inputs whenever the sanitizer above had to fire.
								{
									XMFLOAT4 ggchk2 = target_transform->rotation_local;
									if (ggRotSanitized2)
									{
										XMFLOAT4 gga2, ggb2;
										XMStoreFloat4(&gga2, aR);
										XMStoreFloat4(&ggb2, bR);
										FILE* ggf2 = gg_anim_garbage_file ? fopen(wi::helper::GetDiagnosticPath("anim_garbage.txt").c_str(), "a") : nullptr;
										if (ggf2)
										{
											fprintf(ggf2, "ANIMROT2 tgt=%u path=%d preframe=%d out=(%g,%g,%g,%g) aR=(%g,%g,%g,%g) bR=(%g,%g,%g,%g) t=%g "
												"timer=%g amount=%g playing=%d\n",
												(unsigned)channel.target, (int)channel.path, (int)channel.iUsePreFrame,
												ggchk2.x, ggchk2.y, ggchk2.z, ggchk2.w,
												gga2.x, gga2.y, gga2.z, gga2.w,
												ggb2.x, ggb2.y, ggb2.z, ggb2.w,
												t, animation.timer, animation.amount,
												animation.IsPlaying() ? 1 : 0);
											fclose(ggf2);
										}
									}
								}
							}

							if (target_mesh != nullptr)
							{
								for (size_t j = 0; j < target_mesh->morph_targets.size(); ++j)
								{
									target_mesh->morph_targets[j].weight = wi::math::Lerp(target_mesh->morph_targets[j].weight, animation.morph_weights_temp[j], t);
								}
							}

							if (target_light != nullptr)
							{
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::LIGHT_COLOR:
								{
									target_light->color = wi::math::Lerp(target_light->color, interpolator.f3, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_INTENSITY:
								{
									target_light->intensity = wi::math::Lerp(target_light->intensity, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_RANGE:
								{
									target_light->range = wi::math::Lerp(target_light->range, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_INNERCONE:
								{
									target_light->innerConeAngle = wi::math::Lerp(target_light->innerConeAngle, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::LIGHT_OUTERCONE:
								{
									target_light->outerConeAngle = wi::math::Lerp(target_light->outerConeAngle, interpolator.f, t);
								}
								break;
								default:
									break;
								}
							}

							if (target_sound != nullptr)
							{
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::SOUND_VOLUME:
								{
									target_sound->volume = wi::math::Lerp(target_sound->volume, interpolator.f, t);
								}
								break;
								default:
									break;
								}
							}

							if (target_emitter != nullptr)
							{
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::EMITTER_EMITCOUNT:
								{
									target_emitter->count = wi::math::Lerp(target_emitter->count, interpolator.f, t);
								}
								break;
								default:
									break;
								}
							}

							if (target_camera != nullptr)
							{
								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::CAMERA_FOV:
								{
									target_camera->fov = wi::math::Lerp(target_camera->fov, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::CAMERA_FOCAL_LENGTH:
								{
									target_camera->focal_length = wi::math::Lerp(target_camera->focal_length, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::CAMERA_APERTURE_SIZE:
								{
									target_camera->aperture_size = wi::math::Lerp(target_camera->aperture_size, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::CAMERA_APERTURE_SHAPE:
								{
									target_camera->aperture_shape = wi::math::Lerp(target_camera->aperture_shape, interpolator.f2, t);
								}
								break;
								default:
									break;
								}
							}

							if (target_material != nullptr)
							{
								target_material->SetDirty();

								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::MATERIAL_COLOR:
								{
									target_material->baseColor = wi::math::Lerp(target_material->baseColor, interpolator.f4, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_EMISSIVE:
								{
									target_material->emissiveColor = wi::math::Lerp(target_material->emissiveColor, interpolator.f4, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_ROUGHNESS:
								{
									target_material->roughness = wi::math::Lerp(target_material->roughness, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_METALNESS:
								{
									target_material->metalness = wi::math::Lerp(target_material->metalness, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_REFLECTANCE:
								{
									target_material->reflectance = wi::math::Lerp(target_material->reflectance, interpolator.f, t);
								}
								break;
								case AnimationComponent::AnimationChannel::Path::MATERIAL_TEXMULADD:
								{
									target_material->texMulAdd = wi::math::Lerp(target_material->texMulAdd, interpolator.f4, t);
								}
								break;
								default:
									break;
								}
							}

						}

					//GGMAX
					}

					if (animation.timer > animation.end && animation.speed > 0)
					{
						if (animation.IsLooped())
						{
							animation.timer = animation.start;
							for (auto& channel : animation.channels)
							{
								channel.next_event = 0;
							}
						}
						else if (animation.IsPingPong())
						{
							animation.timer = animation.end;
							animation.speed = -animation.speed;
						}
						else
						{
							animation.timer = animation.end;
							animation.Pause();
						}
					}
					else if (animation.timer < animation.start && animation.speed < 0)
					{
						if (animation.IsLooped())
						{
							animation.timer = animation.end;
							for (auto& channel : animation.channels)
							{
								channel.next_event = 0;
							}
						}
						else if (animation.IsPingPong())
						{
							animation.timer = animation.start;
							animation.speed = -animation.speed;
						}
						else
						{
							animation.timer = animation.start;
							animation.Pause();
						}
					}

					if (animation.IsPlaying())
					{
						animation.timer += dt * animation.speed;
					}
				}

			//GGMAX
			}
		});

		wi::jobsystem::Wait(ctx);

		wi::profiler::EndRange(range);
	}
	void Scene::RunTransformUpdateSystem(wi::jobsystem::context& ctx)
	{
		wi::jobsystem::Dispatch(ctx, (uint32_t)transforms.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			TransformComponent& transform = transforms[args.jobIndex];
			transform.UpdateTransform();
		});
	}
	void Scene::RunHierarchyUpdateSystem(wi::jobsystem::context& ctx)
	{
		// GGMAX 1.36: subtree-parallel hierarchy update — one job per subtree ROOT; each job walks
		// its own subtree depth-first via topdown_hierarchy, CARRYING the accumulated world matrix
		// and ancestor layer mask down the chain. One local-matrix build + one multiply per entity
		// (stock rebuilt the ENTIRE ancestor chain per entity = O(N x depth)), no cross-job
		// dependencies, no barriers. Math note: the product is associated differently than the
		// stock chain walk, so results can differ in the last float ulp — visually identical.
		// gg_hierarchy_levelorder=false restores the stock path.
		if (gg_hierarchy_levelorder)
		{
			WaitBuildTopDownHierarchy(); // roots + topdown children lists must be ready (started at Update() head)
			// Review F9/F11 + 1.36b: the fast path is only valid when the snapshot matches the
			// LIVE hierarchy. Mismatch cases fall through to the stock chain walk below:
			//	- snapshot never built for this scene (Scene::Instantiate temp scene, standalone
			//	  Lua scene, physics calling in before any Update) -> stamps initialized to ~0
			//	- hierarchy mutated since the snapshot build (ragdoll attach/detach, entity
			//	  spawn/delete, streaming churn) -> MUTATION STAMP differs. The count compare
			//	  alone missed same-frame attach+detach pairs (equal count, stale snapshot) —
			//	  freshly attached entities flashed one frame without their parent transform.
			if (gg_hier_snapshot_mutation == gg_hier_mutation_counter.load(std::memory_order_acquire) &&
				gg_hier_snapshot_count == hierarchy.GetCount() && !gg_hier_roots.empty())
			{
				// GGMAX 2.20 instrument: reset before the fan-out; each job contributes once at its end.
				gg_hier_root_count = (uint32_t)gg_hier_roots.size();
				gg_hier_max_subtree.store(0, std::memory_order_relaxed);
				gg_hier_visited.store(0, std::memory_order_relaxed);

				wi::jobsystem::Dispatch(ctx, (uint32_t)gg_hier_roots.size(), 8, [this](wi::jobsystem::JobArgs args) {

					const GGHierRoot& root = gg_hier_roots[args.jobIndex];

					struct StackItem
					{
						Entity entity;
						XMFLOAT4X4 carried_world; // nearest transform-carrying ancestor's FINAL world
						uint32_t carried_mask;    // AND of all layer-carrying ancestors' masks
					};
					static thread_local wi::vector<StackItem> stack; // reused per worker; jobs never nest here
					stack.clear();

					// Seed from the root's parent (not a hierarchy entry itself). Use GetLocalMatrix()
					// — exactly what the stock chain walk multiplied for the terminal ancestor — NOT
					// the stored world: physics calls this system BEFORE TransformUpdateSystem, when
					// a moved parent's world is still last frame's (review F10; for a settled
					// non-hierarchy entity local == world, so steady state is unchanged).
					StackItem seed;
					seed.entity = root.entity;
					const TransformComponent* parent_transform = transforms.GetComponent(root.parent);
					if (parent_transform != nullptr)
					{
						XMStoreFloat4x4(&seed.carried_world, parent_transform->GetLocalMatrix());
					}
					else
					{
						XMStoreFloat4x4(&seed.carried_world, XMMatrixIdentity());
					}
					const LayerComponent* parent_layer = layers.GetComponent(root.parent);
					seed.carried_mask = (parent_layer != nullptr) ? parent_layer->layerMask : ~0u;
					stack.push_back(seed);

					uint32_t processed = 0; // cycle guard for malformed data
					while (!stack.empty() && processed++ < 100000u)
					{
						const StackItem item = stack.back();
						stack.pop_back();

						XMFLOAT4X4 next_world = item.carried_world;
						TransformComponent* transform_child = transforms.GetComponent(item.entity);
						if (transform_child != nullptr)
						{
							const XMMATRIX worldmatrix = transform_child->GetLocalMatrix() * XMLoadFloat4x4(&item.carried_world);
							XMStoreFloat4x4(&transform_child->world, worldmatrix);
							next_world = transform_child->world;
						}

						uint32_t next_mask = item.carried_mask;
						LayerComponent* layer_child = layers.GetComponent(item.entity);
						if (layer_child != nullptr)
						{
							layer_child->propagationMask = item.carried_mask;
							next_mask &= layer_child->layerMask;
						}

						auto it = topdown_hierarchy.find(item.entity);
						if (it != topdown_hierarchy.end())
						{
							for (Entity child : it->second)
							{
								StackItem& c = stack.emplace_back();
								c.entity = child;
								c.carried_world = next_world;
								c.carried_mask = next_mask;
							}
						}
					}

					// GGMAX 2.20: harvest this root's walk length. `processed` is the cycle guard the
					// loop already maintained, so this adds nothing to the hot path — one relaxed CAS
					// loop and one fetch_add per ROOT (not per node).
					uint32_t prev = gg_hier_max_subtree.load(std::memory_order_relaxed);
					while (processed > prev &&
						!gg_hier_max_subtree.compare_exchange_weak(prev, processed, std::memory_order_relaxed))
					{
					}
					gg_hier_visited.fetch_add(processed, std::memory_order_relaxed);

				});
				return;
			}
			// snapshot unusable -> stock chain walk below (review F9/F11)
		}

		wi::jobsystem::Dispatch(ctx, (uint32_t)hierarchy.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			HierarchyComponent& hier = hierarchy[args.jobIndex];
			Entity entity = hierarchy.GetEntity(args.jobIndex);

			TransformComponent* transform_child = transforms.GetComponent(entity);
			XMMATRIX worldmatrix;
			if (transform_child != nullptr)
			{
				worldmatrix = transform_child->GetLocalMatrix();
			}

			LayerComponent* layer_child = layers.GetComponent(entity);
			if (layer_child != nullptr)
			{
				layer_child->propagationMask = ~0u; // clear propagation mask to full
			}

			if (transform_child == nullptr && layer_child == nullptr)
				return;

			Entity parentID = hier.parentID;
			while (parentID != INVALID_ENTITY)
			{
				TransformComponent* transform_parent = transforms.GetComponent(parentID);
				if (transform_child != nullptr && transform_parent != nullptr)
				{
					worldmatrix *= transform_parent->GetLocalMatrix();
				}

				LayerComponent* layer_parent = layers.GetComponent(parentID);
				if (layer_child != nullptr && layer_parent != nullptr)
				{
					layer_child->propagationMask &= layer_parent->layerMask;
				}

				const HierarchyComponent* hier_recursive = hierarchy.GetComponent(parentID);
				if (hier_recursive != nullptr)
				{
					parentID = hier_recursive->parentID;
				}
				else
				{
					parentID = INVALID_ENTITY;
				}
			}

			if (transform_child != nullptr)
			{
				XMStoreFloat4x4(&transform_child->world, worldmatrix);
			}

		});
	}
	void Scene::RunExpressionUpdateSystem(wi::jobsystem::context& ctx)
	{
		for (size_t i = 0; i < expressions.GetCount(); ++i)
		{
			Entity entity = expressions.GetEntity(i);
			ExpressionComponent& expression_mastering = expressions[i];

			// Procedural blink:
			expression_mastering.blink_timer += expression_mastering.blink_frequency * dt;
			if (expression_mastering.blink_timer >= 1)
			{
				int blink = expression_mastering.presets[(int)ExpressionComponent::Preset::Blink];
				if (blink >= 0 && blink < expression_mastering.expressions.size())
				{
					ExpressionComponent::Expression& expression = expression_mastering.expressions[blink];
					expression_mastering.blink_count = std::max(1, expression_mastering.blink_count);
					float one_blink_length = expression_mastering.blink_length * expression_mastering.blink_frequency;
					float all_blink_length = one_blink_length * (float)expression_mastering.blink_count;
					float blink_index = std::floor(wi::math::Lerp(0, (float)expression_mastering.blink_count, (expression_mastering.blink_timer - 1) / all_blink_length));
					float blink_trim = 1 + one_blink_length * blink_index;
					float blink_state = wi::math::InverseLerp(0, one_blink_length, expression_mastering.blink_timer - blink_trim);
					if (blink_state < 0.5f)
					{
						// closing
						expression.weight = wi::math::Lerp(0, 1, saturate(blink_state * 2));
					}
					else
					{
						// opening
						expression.weight = wi::math::Lerp(1, 0, saturate((blink_state - 0.5f) * 2));
					}
					if (expression_mastering.blink_timer >= 1 + all_blink_length)
					{
						expression.weight = 0;
						expression_mastering.blink_timer = -wi::random::GetRandom(0.0f, 1.0f);
					}
					expression.SetDirty();
				}
			}

			// Procedural look:
			if (expression_mastering.look_timer == 0)
			{
				// Roll new random look direction for next look away event:
				float vertical = wi::random::GetRandom(-1.0f, 1.0f);
				float horizontal = wi::random::GetRandom(-1.0f, 1.0f);
				expression_mastering.look_weights[0] = saturate(vertical);
				expression_mastering.look_weights[1] = saturate(-vertical);
				expression_mastering.look_weights[2] = saturate(horizontal);
				expression_mastering.look_weights[3] = saturate(-horizontal);
			}
			expression_mastering.look_timer += expression_mastering.look_frequency * dt;
			if (expression_mastering.look_timer >= 1)
			{
				int looks[] = {
					expression_mastering.presets[(int)ExpressionComponent::Preset::LookDown],
					expression_mastering.presets[(int)ExpressionComponent::Preset::LookUp],
					expression_mastering.presets[(int)ExpressionComponent::Preset::LookLeft],
					expression_mastering.presets[(int)ExpressionComponent::Preset::LookRight],
				};
				for (int idx = 0; idx<arraysize(looks); ++idx)
				{
					int look = looks[idx];
					const float weight = expression_mastering.look_weights[idx];
					if (look >= 0 && look < expression_mastering.expressions.size())
					{
						ExpressionComponent::Expression& expression = expression_mastering.expressions[look];
						float look_state = wi::math::InverseLerp(0, expression_mastering.look_length * expression_mastering.look_frequency, expression_mastering.look_timer - 1);
						if (look_state < 0.25f)
						{
							expression.weight = wi::math::Lerp(0, weight, saturate(look_state * 4));
						}
						else
						{
							expression.weight = wi::math::Lerp(weight, 0, saturate((look_state - 0.75f) * 4));
						}
						expression.SetDirty();
					}
				}
				if (expression_mastering.look_timer >= 1 + expression_mastering.look_length * expression_mastering.look_frequency)
				{
					expression_mastering.look_timer = -wi::random::GetRandom(0.0f, 1.0f);
				}
			}

			// Talking animation based on sound:
			const SoundComponent* sound = sounds.GetComponent(entity);
			const bool voice_playing = sound != nullptr && sound->soundResource.IsValid() && sound->IsPlaying();
			if(voice_playing || expression_mastering.IsForceTalkingEnabled())
			{
				ExpressionComponent::Preset unused_phonemes[4];
				int next = 0;
				for (int phoneme = (int)ExpressionComponent::Preset::Aa; phoneme <= (int)ExpressionComponent::Preset::Oh; phoneme++)
				{
					if (phoneme != (int)expression_mastering.talking_phoneme) // don't allow to select the current phoneme next
					{
						unused_phonemes[next++] = (ExpressionComponent::Preset)phoneme;
						int mouth = expression_mastering.presets[(int)phoneme];
						ExpressionComponent::Expression& expression = expression_mastering.expressions[mouth];
						expression.weight = wi::math::Lerp(expression.weight, 0, 0.4f); // fade out unused
						expression.SetDirty();
					}
				}
				int mouth = expression_mastering.presets[(int)expression_mastering.talking_phoneme];
				ExpressionComponent::Expression& expression = expression_mastering.expressions[mouth];

				if (voice_playing)
				{
					// Take voice sample from audio:
					wi::audio::SampleInfo info = wi::audio::GetSampleInfo(&sound->soundResource.GetSound());
					uint32_t sample_frequency = info.sample_rate * info.channel_count;
					uint64_t current_sample = wi::audio::GetTotalSamplesPlayed(&sound->soundinstance);
					if (sound->IsLooped())
					{
						float total_time = float(current_sample) / float(info.sample_rate);
						if (total_time > sound->soundinstance.loop_begin)
						{
							float loop_length = sound->soundinstance.loop_length > 0 ? sound->soundinstance.loop_length : (float(info.sample_count) / float(sample_frequency));
							float loop_time = std::fmod(total_time - sound->soundinstance.loop_begin, loop_length);
							current_sample = uint64_t(loop_time * info.sample_rate);
						}
					}
					current_sample *= info.channel_count;
					current_sample = std::min(current_sample, info.sample_count);

					float voice = 0;
					const int sample_count = 64;
					for (int sam = 0; sam < sample_count; ++sam)
					{
						voice = std::max(voice, std::abs((float)info.samples[std::min(current_sample + sam, info.sample_count)] / 32768.0f));
					}
					const float strength = 0.4f;
					if (voice > 0.1f)
					{
						expression.weight = wi::math::Lerp(expression.weight, 1, strength);
					}
					else
					{
						expression.weight = wi::math::Lerp(expression.weight, 0, strength);
					}
				}
				else
				{
					float wave = std::sin(time * 30) * 0.5f + 0.5f;
					expression.weight = wave;
				}

				float prev_slope = expression_mastering.talking_weight_prev - expression_mastering.talking_weight_prev_prev;
				float curr_slope = expression.weight - expression_mastering.talking_weight_prev;
				expression_mastering.talking_weight_prev_prev = expression_mastering.talking_weight_prev;
				expression_mastering.talking_weight_prev = expression.weight;
				if (prev_slope < 0 && curr_slope > 0)
				{
					// New phoneme when voice slope valley is detected:
					expression_mastering.talking_phoneme = unused_phonemes[wi::random::GetRandom(0, (int)arraysize(unused_phonemes) - 1)];
				}

				expression.SetDirty();
			}
			else if (expression_mastering._flags & ExpressionComponent::TALKING_ENDED)
			{
				// When talking ended, smoothly blend out all phoneme expressions:
				bool talking_active = false;
				int phonemes[] = {
					expression_mastering.presets[(int)ExpressionComponent::Preset::Aa],
					expression_mastering.presets[(int)ExpressionComponent::Preset::Ih],
					expression_mastering.presets[(int)ExpressionComponent::Preset::Ou],
					expression_mastering.presets[(int)ExpressionComponent::Preset::Ee],
					expression_mastering.presets[(int)ExpressionComponent::Preset::Oh],
				};
				for (auto& phoneme : phonemes)
				{
					if (phoneme < 0)
						continue;
					auto& expression = expression_mastering.expressions[phoneme];
					expression.weight = wi::math::Lerp(expression.weight, 0, 0.4f);
					expression.SetDirty();
					if (expression.weight > 0)
						talking_active = true;
				}
				if (!talking_active)
				{
					expression_mastering._flags &= ~ExpressionComponent::TALKING_ENDED;
				}
			}

			float overrideMouthBlend = 0;
			float overrideBlinkBlend = 0;
			float overrideLookBlend = 0;

			// Pass 1: reset targets that will be modified by expressions:
			//	Also accumulate override weights
			for(ExpressionComponent::Expression& expression : expression_mastering.expressions)
			{
				if (expression.weight > 0)
				{
					const float blend = expression.IsBinary() ? 1 : expression.weight;
					if (expression.override_mouth == ExpressionComponent::Override::Block)
					{
						overrideMouthBlend += 1;
					}
					if (expression.override_mouth == ExpressionComponent::Override::Blend)
					{
						overrideMouthBlend += blend;
					}
					if (expression.override_blink == ExpressionComponent::Override::Block)
					{
						overrideBlinkBlend += 1;
					}
					if (expression.override_blink == ExpressionComponent::Override::Blend)
					{
						overrideBlinkBlend += blend;
					}
					if (expression.override_look == ExpressionComponent::Override::Block)
					{
						overrideLookBlend += 1;
					}
					if (expression.override_look == ExpressionComponent::Override::Blend)
					{
						overrideLookBlend += blend;
					}
				}

				if (!expression.IsDirty())
					continue;

				for (const ExpressionComponent::Expression::MorphTargetBinding& morph_target_binding : expression.morph_target_bindings)
				{
					MeshComponent* mesh = meshes.GetComponent(morph_target_binding.meshID);
					if (mesh != nullptr && (int)mesh->morph_targets.size() > morph_target_binding.index)
					{
						MeshComponent::MorphTarget& morph_target = mesh->morph_targets[morph_target_binding.index];
						if (morph_target.weight > 0)
						{
							morph_target.weight = 0;
						}
					}
				}
			}

			// Override weights are factored in:
			const int mouths[] = {
				expression_mastering.presets[(int)ExpressionComponent::Preset::Aa],
				expression_mastering.presets[(int)ExpressionComponent::Preset::Ih],
				expression_mastering.presets[(int)ExpressionComponent::Preset::Ou],
				expression_mastering.presets[(int)ExpressionComponent::Preset::Ee],
				expression_mastering.presets[(int)ExpressionComponent::Preset::Oh],
			};
			for (int mouth : mouths)
			{
				if (mouth >= 0 && mouth < expression_mastering.expressions.size())
				{
					ExpressionComponent::Expression& expression = expression_mastering.expressions[mouth];
					expression.weight *= 1 - saturate(overrideMouthBlend);
				}
			}
			const int blinks[] = {
				expression_mastering.presets[(int)ExpressionComponent::Preset::Blink],
				expression_mastering.presets[(int)ExpressionComponent::Preset::BlinkLeft],
				expression_mastering.presets[(int)ExpressionComponent::Preset::BlinkRight],
			};
			for (int blink : blinks)
			{
				if (blink >= 0 && blink < expression_mastering.expressions.size())
				{
					ExpressionComponent::Expression& expression = expression_mastering.expressions[blink];
					expression.weight *= 1 - saturate(overrideBlinkBlend);
				}
			}
			const int looks[] = {
				expression_mastering.presets[(int)ExpressionComponent::Preset::LookUp],
				expression_mastering.presets[(int)ExpressionComponent::Preset::LookDown],
				expression_mastering.presets[(int)ExpressionComponent::Preset::LookLeft],
				expression_mastering.presets[(int)ExpressionComponent::Preset::LookRight],
			};
			for (int look : looks)
			{
				if (look >= 0 && look < expression_mastering.expressions.size())
				{
					ExpressionComponent::Expression& expression = expression_mastering.expressions[look];
					expression.weight *= 1 - saturate(overrideLookBlend);
				}
			}

			// Pass 2: apply expressions:
			for (ExpressionComponent::Expression& expression : expression_mastering.expressions)
			{
				if (!expression.IsDirty())
					continue;

				expression.SetDirty(false);
				const float blend = expression.IsBinary() ? (expression.weight > 0 ? 1 : 0) : expression.weight;

				for (const ExpressionComponent::Expression::MorphTargetBinding& morph_target_binding : expression.morph_target_bindings)
				{
					MeshComponent* mesh = meshes.GetComponent(morph_target_binding.meshID);
					if (mesh != nullptr && (int)mesh->morph_targets.size() > morph_target_binding.index)
					{
						MeshComponent::MorphTarget& morph_target = mesh->morph_targets[morph_target_binding.index];
						morph_target.weight = wi::math::Lerp(morph_target.weight, morph_target_binding.weight, blend);
					}
				}
			}
		}
	}
	void Scene::RunProceduralAnimationUpdateSystem(wi::jobsystem::context& ctx)
	{
		auto range = wi::profiler::BeginRangeCPU("Procedural Animations");

		// Character IK foot placement, should be after animations and hierarchy update:
		for (size_t i = 0; i < characters.GetCount(); ++i)
		{
			CharacterComponent& character = characters[i];
			if (!character.IsActive())
			{
				if (character.left_foot != INVALID_ENTITY && inverse_kinematics.Contains(character.left_foot))
				{
					inverse_kinematics.GetComponent(character.left_foot)->SetDisabled();
				}
				if (character.right_foot != INVALID_ENTITY && inverse_kinematics.Contains(character.right_foot))
				{
					inverse_kinematics.GetComponent(character.right_foot)->SetDisabled();
				}
				continue;
			}
			if (character.left_foot != INVALID_ENTITY && character.right_foot != INVALID_ENTITY)
				continue;
			HumanoidComponent* humanoid = humanoids.GetComponent(character.humanoidEntity);
			if (humanoid == nullptr)
				continue;
			character.left_foot = humanoid->bones[size_t(HumanoidComponent::HumanoidBone::LeftFoot)];
			if (!inverse_kinematics.Contains(character.left_foot))
			{
				InverseKinematicsComponent& ik = inverse_kinematics.Create(character.left_foot);
				ik.use_target_position = true;
				ik.chain_length = 2;
				ik.iteration_count = 10;
			}
			character.right_foot = humanoid->bones[size_t(HumanoidComponent::HumanoidBone::RightFoot)];
			if (!inverse_kinematics.Contains(character.right_foot))
			{
				InverseKinematicsComponent& ik = inverse_kinematics.Create(character.right_foot);
				ik.use_target_position = true;
				ik.chain_length = 2;
				ik.iteration_count = 10;
			}
		}
		wi::jobsystem::Dispatch(ctx, (uint32_t)characters.GetCount(), 1, [&](wi::jobsystem::JobArgs args) {
			CharacterComponent& character = characters[args.jobIndex];
			if (!character.IsActive())
				return;
			if (character.left_foot == INVALID_ENTITY || character.right_foot == INVALID_ENTITY)
				return;
			if (character.humanoidEntity == INVALID_ENTITY)
				return;
			HumanoidComponent* humanoid = humanoids.GetComponent(character.humanoidEntity);
			if (humanoid == nullptr)
				return;

			Entity entity = characters.GetEntity(args.jobIndex);
			uint32_t layer = 0;
			LayerComponent* layercomponent = layers.GetComponent(entity);
			if (layercomponent != nullptr)
			{
				layer = layercomponent->GetLayerMask();
			}

			float base_y = character.position.y;
			Entity ik_foot = INVALID_ENTITY;
			XMFLOAT3 ik_pos = XMFLOAT3(0, 0, 0);
			XMFLOAT3 left_pos = XMFLOAT3(0, 0, 0);
			XMFLOAT3 right_pos = XMFLOAT3(0, 0, 0);
			TransformComponent* left_transform = transforms.GetComponent(character.left_foot);
			TransformComponent* right_transform = transforms.GetComponent(character.right_foot);
			if (left_transform != nullptr && right_transform != nullptr)
			{
				left_pos = left_transform->GetPosition();
				right_pos = right_transform->GetPosition();
			}

			if (character.IsFootPlacementEnabled() && character.ground_intersect)
			{
				// Compute root offset :
				// I determine which foot wants to step on lower ground, that will offset whole root downwards
				// 	The other foot will be the upper foot which will be later attached an Inverse Kinematics(IK) effector
				Capsule character_capsule = character.GetCapsule();
				Ray left_ray(XMFLOAT3(left_pos.x, character_capsule.base.y + 0.5f, left_pos.z), XMFLOAT3(0, -1, 0), 0, 1);
				Ray right_ray(XMFLOAT3(right_pos.x, character_capsule.base.y + 0.5f, right_pos.z), XMFLOAT3(0, -1, 0), 0, 1);
				RayIntersectionResult left_result = Intersects(left_ray, FILTER_NAVIGATION_MESH | FILTER_COLLIDER, ~layer);
				RayIntersectionResult right_result = Intersects(right_ray, FILTER_NAVIGATION_MESH | FILTER_COLLIDER, ~layer);
				float left_diff = 0;
				float right_diff = 0;
				if (left_result.entity != INVALID_ENTITY)
				{
					left_diff = left_result.position.y - base_y;
				}
				if (right_result.entity != INVALID_ENTITY)
				{
					right_diff = right_result.position.y - base_y;
				}
				float diff = left_diff;
				if (left_result.position.y > right_result.position.y + 0.01f)
				{
					diff = right_diff;
					if (left_result.entity != INVALID_ENTITY)
					{
						ik_foot = character.left_foot;
						ik_pos = left_result.position;
					}
				}
				else
				{
					if (right_result.entity != INVALID_ENTITY)
					{
						ik_foot = character.right_foot;
						ik_pos = right_result.position;
					}
				}
				character.foot_offset = wi::math::Lerp(character.foot_offset, diff, saturate(5 * dt));
			}
			else
			{
				character.foot_offset = wi::math::Lerp(character.foot_offset, 0.0f, saturate(5 * dt));
			}

			TransformComponent* humanoid_transform = transforms.GetComponent(character.humanoidEntity);
			if (humanoid_transform != nullptr)
			{
				// Offset root transform to lower foot pos:
				humanoid_transform->translation_local.y = character.foot_offset;
				humanoid_transform->SetDirty();
			}

			const float foot_blend = dt == 0.0f ? 1.0f : saturate(0.5f * dt * 60.0f); // teleport immediately when dt is 0 (initial placement)

			// Ease out inverse kinematics by default:
			if (inverse_kinematics.Contains(character.left_foot))
			{
				InverseKinematicsComponent& ik = *inverse_kinematics.GetComponent(character.left_foot);
				ik.target_position = wi::math::Lerp(ik.target_position, left_pos, foot_blend);
			}
			if (inverse_kinematics.Contains(character.right_foot))
			{
				InverseKinematicsComponent& ik = *inverse_kinematics.GetComponent(character.right_foot);
				ik.target_position = wi::math::Lerp(ik.target_position, right_pos, foot_blend);
			}

			// The upper foot will use IK:
			if (ik_foot != INVALID_ENTITY && inverse_kinematics.Contains(ik_foot))
			{
				InverseKinematicsComponent& ik = *inverse_kinematics.GetComponent(ik_foot);
				ik_pos.y += 0.16f;
				ik.target_position = wi::math::Lerp(ik.target_position, ik_pos, foot_blend);
#if 0
				// Debug draw foot target:
				locker.lock();
				wi::renderer::RenderablePoint point;
				point.position = ik.target_position;
				point.color = XMFLOAT4(1, 1, 0, 1);
				point.size = 0.1f;
				wi::renderer::DrawPoint(point);
				locker.unlock();
#endif
			}
		});
		wi::jobsystem::Wait(ctx);

		if (inverse_kinematics.GetCount() > 0 || humanoids.GetCount() > 0)
		{
			transforms_temp = transforms.GetComponentArray(); // make copy
		}

		std::atomic_bool recompute_hierarchy{ false };

		wi::jobsystem::Dispatch(ctx,(uint32_t)inverse_kinematics.GetCount(),1,[this, &recompute_hierarchy](wi::jobsystem::JobArgs args){
			const InverseKinematicsComponent& ik = inverse_kinematics[args.jobIndex];
			if (ik.IsDisabled())
				return;
			Entity entity = inverse_kinematics.GetEntity(args.jobIndex);
			size_t transform_index = transforms.GetIndex(entity);
			const HierarchyComponent* hier = hierarchy.GetComponent(entity);
			if (transform_index == INVALID_INDEX || hier == nullptr)
				return;
			TransformComponent& transform = transforms_temp[transform_index];

			XMVECTOR target_pos;
			if (ik.use_target_position)
			{
				target_pos = XMLoadFloat3(&ik.target_position);
			}
			else
			{
				size_t target_index = transforms.GetIndex(ik.target);
				if (target_index == INVALID_INDEX)
					return;
				TransformComponent& target = transforms_temp[target_index];
				target_pos = target.GetPositionV();
			}

			struct ChainLink
			{
				TransformComponent* transform = nullptr;
				bool constrain = false;
				XMFLOAT3 constraint_min = XMFLOAT3(0, 0, 0);
				XMFLOAT3 constraint_max = XMFLOAT3(0, 0, 0);
			};
			ChainLink stack[32] = {};

			for (uint32_t iteration = 0; iteration < ik.iteration_count; ++iteration)
			{
				Entity parent_entity = hier->parentID;
				TransformComponent* child_transform = &transform;

				for (uint32_t chain = 0; chain < std::min(ik.chain_length, (uint32_t)arraysize(stack)); ++chain)
				{
					recompute_hierarchy.store(true); // any IK will trigger a full transform hierarchy recompute step at the end(**)

					// stack stores all traversed chain links so far:
					ChainLink& link = stack[chain];
					link.transform = child_transform;

					// Compute required parent rotation that moves ik transform closer to target transform:
					size_t parent_index = transforms.GetIndex(parent_entity);
					if (parent_index == INVALID_INDEX)
						continue;
					TransformComponent& parent_transform = transforms_temp[parent_index];
					const XMVECTOR parent_pos = parent_transform.GetPositionV();
					const XMVECTOR dir_parent_to_ik = XMVector3Normalize(transform.GetPositionV() - parent_pos);
					const XMVECTOR dir_parent_to_target = XMVector3Normalize(target_pos - parent_pos);

					// Check if this transform is part of a humanoid and need some constraining:
					if (iteration == 0)
					{
						for (size_t humanoid_idx = 0; (humanoid_idx < humanoids.GetCount()) && !link.constrain; ++humanoid_idx)
						{
							const HumanoidComponent& humanoid = humanoids[humanoid_idx];
							int bone_type_idx = 0;
							for (auto& bone : humanoid.bones)
							{
								if (bone == parent_entity)
								{
									switch ((HumanoidComponent::HumanoidBone)bone_type_idx)
									{
									default:
										break;
									case HumanoidComponent::HumanoidBone::LeftUpperLeg:
									case HumanoidComponent::HumanoidBone::RightUpperLeg:
										link.constrain = true;
										link.constraint_min = XMFLOAT3(XM_PI * 0.6f, XM_PI * 0.1f, XM_PI * 0.1f);
										link.constraint_max = XMFLOAT3(XM_PI * 0.1f, XM_PI * 0.1f, XM_PI * 0.1f);
										break;
									case HumanoidComponent::HumanoidBone::LeftLowerLeg:
									case HumanoidComponent::HumanoidBone::RightLowerLeg:
										link.constrain = true;
										link.constraint_min = XMFLOAT3(0, 0, 0);
										link.constraint_max = XMFLOAT3(XM_PI * 0.8f, 0, 0);
										break;
									}
								}
								bone_type_idx++;
							}

							if (link.constrain && humanoid.knee_bending < 0)
							{
								std::swap(link.constraint_min, link.constraint_max);
							}
						}
					}

					XMVECTOR Q;
					if (link.constrain)
					{
						// Apply constrained rotation:
						Q = XMQuaternionIdentity();
						XMMATRIX W = XMLoadFloat4x4(&parent_transform.world);
						const float iteration_count_rcp = 1.0f / (float)ik.iteration_count;
						for (int axis_idx = 0; axis_idx < 3; ++axis_idx)
						{
							XMFLOAT3 axis_floats = XMFLOAT3(0, 0, 0);
							((float*)&axis_floats)[axis_idx] = 1;
							XMVECTOR axis = XMLoadFloat3(&axis_floats);
							const float axis_min = ((float*)&link.constraint_min)[axis_idx] * iteration_count_rcp;
							const float axis_max = ((float*)&link.constraint_max)[axis_idx] * iteration_count_rcp;
							axis = XMVector3Normalize(XMVector3TransformNormal(axis, W));
							const XMVECTOR projA = XMVector3Normalize(dir_parent_to_ik - axis * XMVector3Dot(axis, dir_parent_to_ik));
							const XMVECTOR projB = XMVector3Normalize(dir_parent_to_target - axis * XMVector3Dot(axis, dir_parent_to_target));
							float angle = XMVectorGetX(XMVector3AngleBetweenNormals(projA, projB));
							if (XMVectorGetX(XMVector3Dot(XMVector3Cross(projA, projB), axis)) < 0)
							{
								angle = XM_2PI - std::min(angle, axis_min);
							}
							else
							{
								angle = std::min(angle, axis_max);
							}
							const XMVECTOR Q1 = XMQuaternionNormalize(XMQuaternionRotationNormal(axis, angle));
							W = XMMatrixRotationQuaternion(Q1) * W;
							Q = XMQuaternionMultiply(Q1, Q);
						}
						Q = XMQuaternionNormalize(Q);
					}
					else
					{
						// Simple shortest rotation without constraint:
						const XMVECTOR axis = XMVector3Normalize(XMVector3Cross(dir_parent_to_ik, dir_parent_to_target));
						const float angle = XMScalarACos(XMVectorGetX(XMVector3Dot(dir_parent_to_ik, dir_parent_to_target)));
						Q = XMQuaternionNormalize(XMQuaternionRotationNormal(axis, angle));
					}

					// parent to world space:
					parent_transform.ApplyTransform();
					// rotate parent:
					parent_transform.Rotate(Q);
					parent_transform.UpdateTransform();
					// parent back to local space (if parent has parent):
					const HierarchyComponent* hier_parent = hierarchy.GetComponent(parent_entity);
					if (hier_parent != nullptr)
					{
						Entity parent_of_parent_entity = hier_parent->parentID;
						size_t parent_of_parent_index = transforms.GetIndex(parent_of_parent_entity);
						if (parent_of_parent_index != INVALID_INDEX)
						{
							const TransformComponent* transform_parent_of_parent = &transforms_temp[parent_of_parent_index];
							XMMATRIX parent_of_parent_inverse = XMMatrixInverse(nullptr, XMLoadFloat4x4(&transform_parent_of_parent->world));
							parent_transform.MatrixTransform(parent_of_parent_inverse);
							// Do not call UpdateTransform() here, to keep parent world matrix in world space!
						}
					}

					// update chain from parent to children:
					const TransformComponent* recurse_parent = &parent_transform;
					for (int recurse_chain = (int)chain; recurse_chain >= 0; --recurse_chain)
					{
						stack[recurse_chain].transform->UpdateTransform_Parented(*recurse_parent);
						recurse_parent = stack[recurse_chain].transform;
					}

					if (hier_parent == nullptr)
					{
						// chain root reached, exit
						break;
					}

					// move up in the chain by one:
					child_transform = &parent_transform;
					parent_entity = hier_parent->parentID;
					assert(chain < (uint32_t)arraysize(stack) - 1); // if this is encountered, just extend stack array size

				}
			}
		});

		wi::jobsystem::Wait(ctx); // sync needed when there is IK on character arm/leg, and also arm/leg spacing!

		wi::jobsystem::Dispatch(ctx, (uint32_t)humanoids.GetCount(), 1, [this, &recompute_hierarchy](wi::jobsystem::JobArgs args) {
			Entity humanoidEntity = humanoids.GetEntity(args.jobIndex);
			HumanoidComponent& humanoid = humanoids[args.jobIndex];

			// The head is always taken as reference frame transform even for the eyes:
			//	Note: taking eye reference frame transform for the eyes was causing issue with VRM 1.0 because eyes were rotated differently than head
			const Entity headBone = humanoid.bones[size_t(HumanoidComponent::HumanoidBone::Head)];
			if (headBone == INVALID_ENTITY)
				return;
			const size_t headBoneIndex = transforms.GetIndex(headBone);
			if (headBoneIndex == INVALID_INDEX)
				return;
			const TransformComponent& head_transform = transforms_temp[headBoneIndex];

			const XMVECTOR UP = XMVectorSet(0, 1, 0, 0);
			const XMVECTOR SIDE = XMVectorSet(1, 0, 0, 0);
			const XMVECTOR FORWARD = XMVectorSet(0, 0, humanoid.default_facing, 0);

			struct LookAtSource
			{
				HumanoidComponent::HumanoidBone type;
				XMFLOAT2* rotation_max;
				float* rotation_speed;
				XMFLOAT4* lookAtDeltaRotationState;
			};
			LookAtSource sources[] = {
				{ HumanoidComponent::HumanoidBone::Head, &humanoid.head_rotation_max, &humanoid.head_rotation_speed, &humanoid.lookAtDeltaRotationState_Head },
				{ HumanoidComponent::HumanoidBone::LeftEye, &humanoid.eye_rotation_max, &humanoid.eye_rotation_speed, &humanoid.lookAtDeltaRotationState_LeftEye },
				{ HumanoidComponent::HumanoidBone::RightEye, &humanoid.eye_rotation_max, &humanoid.eye_rotation_speed, &humanoid.lookAtDeltaRotationState_RightEye },
			};

			if (humanoid.IsLookAtEnabled() && humanoid.lookAtEntity != INVALID_ENTITY)
			{
				const TransformComponent* lookatTransform = transforms.GetComponent(humanoid.lookAtEntity);
				if (lookatTransform != nullptr)
				{
					humanoid.lookAt = lookatTransform->GetPosition();
				}
			}

			for (auto& source : sources)
			{
				const Entity bone = humanoid.bones[size_t(source.type)];
				if (bone == INVALID_ENTITY)
					continue;
				const size_t boneIndex = transforms.GetIndex(bone);
				if (boneIndex == INVALID_INDEX)
					continue;

				if (boneIndex < transforms_temp.size())
				{
					recompute_hierarchy.store(true);
					TransformComponent& transform = transforms_temp[boneIndex];
					XMVECTOR Q = XMQuaternionIdentity();

					if (humanoid.IsLookAtEnabled())
					{
						const HierarchyComponent* hier = hierarchy.GetComponent(bone);
						size_t parent_index = hier == nullptr ? INVALID_INDEX : transforms.GetIndex(hier->parentID);
						if (parent_index != INVALID_INDEX)
						{
							const TransformComponent& parent_transform = transforms_temp[parent_index];
							transform.UpdateTransform_Parented(parent_transform);
						}

						const XMVECTOR P = transform.GetPositionV();
						const XMMATRIX HeadW = XMLoadFloat4x4(&head_transform.world); // take it inside iteration loop!
						const XMMATRIX HeadInverseW = XMMatrixInverse(nullptr, HeadW); // take it inside iteration loop!
						const XMVECTOR TARGET = XMVector3Normalize(XMVector3TransformNormal(XMLoadFloat3(&humanoid.lookAt) - P, HeadInverseW));
						const XMVECTOR TARGET_HORIZONTAL = XMVector3Normalize(XMVectorSetY(TARGET, 0));
						const XMVECTOR TARGET_VERTICAL = XMVector3Normalize(XMVectorSetX(TARGET, 0) + FORWARD);

						const float angle_horizontal = wi::math::GetAngle(FORWARD, TARGET_HORIZONTAL, UP, source.rotation_max->x);
						const float angle_vertical = wi::math::GetAngle(FORWARD, TARGET_VERTICAL, SIDE, source.rotation_max->y);

						Q = XMQuaternionNormalize(XMQuaternionRotationRollPitchYaw(angle_vertical, angle_horizontal, 0));

#if 0
						wi::renderer::RenderableLine line;
						line.color_start = XMFLOAT4(0, 0, 1, 1);
						line.color_end = XMFLOAT4(0, 1, 0, 1);
						XMVECTOR E = P + FORWARD;
						XMStoreFloat3(&line.start, P);
						XMStoreFloat3(&line.end, E);
						wi::renderer::DrawLine(line);

						line.color_end = XMFLOAT4(1, 0, 0, 1);
						E = P + TARGET;
						XMStoreFloat3(&line.end, E);
						wi::renderer::DrawLine(line);

						line.color_start = line.color_end = XMFLOAT4(1, 0, 1, 1);
						E = P + UP;
						XMStoreFloat3(&line.end, E);
						wi::renderer::DrawLine(line);

						line.color_start = line.color_end = XMFLOAT4(1, 1, 0, 1);
						E = P + SIDE;
						XMStoreFloat3(&line.end, E);
						wi::renderer::DrawLine(line);

						std::string text = "angle_horizontal = " + std::to_string(angle_horizontal);
						text += "\nangle_vertical = " + std::to_string(angle_vertical);
						wi::renderer::DebugTextParams textparams;
						textparams.flags |= wi::renderer::DebugTextParams::CAMERA_FACING;
						textparams.flags |= wi::renderer::DebugTextParams::CAMERA_SCALING;
						textparams.position = humanoid.lookAt;
						textparams.scaling = 0.8f;
						wi::renderer::DrawDebugText(text.c_str(), textparams);
#endif
					}

					Q = XMQuaternionSlerp(XMLoadFloat4(source.lookAtDeltaRotationState), Q, *source.rotation_speed);
					Q = XMQuaternionNormalize(Q);
					XMStoreFloat4(source.lookAtDeltaRotationState, Q);

					// Local space and world space updated separately:
					transform.Rotate(Q); // local space for having hierarchy recompute at the end
					XMMATRIX W = XMLoadFloat4x4(&transform.world);
					W = XMMatrixRotationQuaternion(Q) * W;
					XMStoreFloat4x4(&transform.world, W); // world space to have immediate feedback from parent to child (head -> eyes)

				}
			}

			if (humanoid.arm_spacing != 0.0f)
			{
				recompute_hierarchy.store(true);
				size_t left_arm = transforms.GetIndex(humanoid.bones[(size_t)HumanoidComponent::HumanoidBone::LeftUpperArm]);
				size_t right_arm = transforms.GetIndex(humanoid.bones[(size_t)HumanoidComponent::HumanoidBone::RightUpperArm]);
				if (left_arm != INVALID_INDEX)
				{
					transforms_temp[left_arm].Rotate(XMQuaternionRotationNormal(FORWARD, -humanoid.arm_spacing * XM_PIDIV4));
				}
				if (right_arm != INVALID_INDEX)
				{
					transforms_temp[right_arm].Rotate(XMQuaternionRotationNormal(FORWARD, humanoid.arm_spacing * XM_PIDIV4));
				}
			}
			if (humanoid.leg_spacing != 0.0f)
			{
				recompute_hierarchy.store(true);
				size_t left_leg = transforms.GetIndex(humanoid.bones[(size_t)HumanoidComponent::HumanoidBone::LeftUpperLeg]);
				size_t right_leg = transforms.GetIndex(humanoid.bones[(size_t)HumanoidComponent::HumanoidBone::RightUpperLeg]);
				if (left_leg != INVALID_INDEX)
				{
					transforms_temp[left_leg].Rotate(XMQuaternionRotationNormal(FORWARD, -humanoid.leg_spacing * XM_PIDIV4));
				}
				if (right_leg != INVALID_INDEX)
				{
					transforms_temp[right_leg].Rotate(XMQuaternionRotationNormal(FORWARD, humanoid.leg_spacing * XM_PIDIV4));
				}
			}
		});

		wi::jobsystem::Wait(ctx);

		if (recompute_hierarchy.load())
		{
			wi::jobsystem::Dispatch(ctx, (uint32_t)hierarchy.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

				HierarchyComponent& hier = hierarchy[args.jobIndex];
				Entity entity = hierarchy.GetEntity(args.jobIndex);
				size_t child_index = transforms.GetIndex(entity);
				if (child_index == INVALID_INDEX)
					return;

				TransformComponent& transform_child = transforms_temp[child_index];
				XMMATRIX worldmatrix = transform_child.GetLocalMatrix();

				Entity parentID = hier.parentID;
				while (parentID != INVALID_ENTITY)
				{
					size_t parent_index = transforms.GetIndex(parentID);
					if (parent_index == INVALID_INDEX)
						break;
					TransformComponent& transform_parent = transforms_temp[parent_index];
					worldmatrix *= transform_parent.GetLocalMatrix();

					const HierarchyComponent* hier_recursive = hierarchy.GetComponent(parentID);
					if (hier_recursive != nullptr)
					{
						parentID = hier_recursive->parentID;
					}
					else
					{
						parentID = INVALID_ENTITY;
					}
				}

				// Now the real (not temp) transform world matrix is updated:
				XMStoreFloat4x4(&transforms[child_index].world, worldmatrix);

				});

			wi::jobsystem::Wait(ctx);
		}

		// Colliders:
		wi::jobsystem::Wait(collider_bvh_workload); // waits for BVH build and collider counts
		std::swap(collider_bvh, collider_bvh_next);
		const size_t size =
			sizeof(wi::primitive::AABB) * collider_count_cpu +
			sizeof(wi::primitive::AABB) * collider_count_gpu +
			sizeof(ColliderComponent) * collider_count_cpu +
			sizeof(ColliderComponent) * collider_count_gpu
		;

		// see comments further up the file on why we need this
		collider_deinterleaved_data.reserve(size + 31);
		ASAN_UNPOISON_MEMORY_REGION(collider_deinterleaved_data.data(), size + 31);
		uint64_t padding_needed = (32 - (uint64_t)collider_deinterleaved_data.data() % 32) % 32;

		colliders_cpu = reinterpret_cast<ColliderComponent*>(collider_deinterleaved_data.data() + padding_needed);
		colliders_gpu = colliders_cpu + collider_count_cpu;
		aabb_colliders_cpu = reinterpret_cast<wi::primitive::AABB*>(colliders_gpu + collider_count_gpu);
		aabb_colliders_gpu = aabb_colliders_cpu + collider_count_cpu;

		wi::jobsystem::Dispatch(ctx, (uint32_t)colliders.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			ColliderComponent& collider = colliders[args.jobIndex];
			Entity entity = colliders.GetEntity(args.jobIndex);
			const TransformComponent* transform = transforms.GetComponent(entity);
			if (transform == nullptr)
				return;

			XMFLOAT3 scale = transform->GetScale();
			collider.sphere.radius = collider.radius * std::max(scale.x, std::max(scale.y, scale.z));
			collider.capsule.radius = collider.sphere.radius;

			XMMATRIX W = XMLoadFloat4x4(&transform->world);
			XMVECTOR offset = XMLoadFloat3(&collider.offset);
			XMVECTOR tail = XMLoadFloat3(&collider.tail);
			offset = XMVector3Transform(offset, W);
			tail = XMVector3Transform(tail, W);

			XMStoreFloat3(&collider.sphere.center, offset);
			XMVECTOR N = XMVector3Normalize(offset - tail);
			offset += N * collider.capsule.radius;
			tail -= N * collider.capsule.radius;
			XMStoreFloat3(&collider.capsule.base, offset);
			XMStoreFloat3(&collider.capsule.tip, tail);

			AABB aabb;

			switch (collider.shape)
			{
			default:
			case ColliderComponent::Shape::Sphere:
				aabb.createFromHalfWidth(collider.sphere.center, XMFLOAT3(collider.sphere.radius, collider.sphere.radius, collider.sphere.radius));
				break;
			case ColliderComponent::Shape::Capsule:
				aabb = collider.capsule.getAABB();
				break;
			case ColliderComponent::Shape::Plane:
			{
				collider.plane.origin = collider.sphere.center;
				XMVECTOR N = XMVectorSet(0, 1, 0, 0);
				N = XMVector3Normalize(XMVector3TransformNormal(N, W));
				XMStoreFloat3(&collider.plane.normal, N);

				aabb.createFromHalfWidth(XMFLOAT3(0, 0, 0), XMFLOAT3(1, 1, 1));

				XMMATRIX PLANE = XMMatrixScaling(collider.radius, 1, collider.radius);
				PLANE = PLANE * XMMatrixTranslationFromVector(XMLoadFloat3(&collider.offset));
				PLANE = PLANE * W;
				aabb = aabb.transform(PLANE);

				PLANE = XMMatrixInverse(nullptr, PLANE);
				XMStoreFloat4x4(&collider.plane.projection, PLANE);
			}
			break;
			}

			const LayerComponent* layer = layers.GetComponent(entity);
			if (layer != nullptr)
			{
				collider.layerMask = layer->GetLayerMask();
			}

			if (collider.IsCPUEnabled())
			{
				colliders_cpu[collider.cpu_index] = collider;
				aabb_colliders_cpu[collider.cpu_index] = aabb;
			}
			if (collider.IsGPUEnabled())
			{
				colliders_gpu[collider.gpu_index] = collider;
				aabb_colliders_gpu[collider.gpu_index] = aabb;
			}

		});

		wi::jobsystem::Wait(ctx);
		collider_bvh.Update(aabb_colliders_cpu, collider_count_cpu);

		// Springs:
		wi::jobsystem::Wait(spring_dependency_scan_workload);
		if (dt > 0)
		{
			wi::jobsystem::Dispatch(ctx, (uint32_t)spring_queues.size(), 1, [this](wi::jobsystem::JobArgs args) {
				UpdateSpringsTopDownRecursive(nullptr, *spring_queues[args.jobIndex]);
			});
			wi::jobsystem::Wait(ctx);
		}

		if (collider_count_cpu > 0)
		{
			// Issue the bvh rebuild on a background thread, the result will be used next frame...
			collider_bvh_workload.priority = wi::jobsystem::Priority::Low;
			wi::jobsystem::Execute(collider_bvh_workload, [this](wi::jobsystem::JobArgs args) {
				collider_bvh_next.Build(aabb_colliders_cpu, collider_count_cpu);
			});
		}

		wi::profiler::EndRange(range);
	}
	void Scene::RunArmatureUpdateSystem(wi::jobsystem::context& ctx)
	{
		// disable pointer-overflow UBSAN check because adding an offset to a nullptr is UB.
		// we only calculate but never use the value in that case, so it should be fine
		wi::jobsystem::Dispatch(ctx, (uint32_t)armatures.GetCount(), 1, [&](wi::jobsystem::JobArgs args) NO_SANITIZE("pointer-overflow") {

			ArmatureComponent& armature = armatures[args.jobIndex];
			Entity entity = armatures.GetEntity(args.jobIndex);
			if (!transforms.Contains(entity))
				return;
			const TransformComponent& transform = *transforms.GetComponent(entity);

			// The transform world matrices are in world space, but skinning needs them in armature-local space, 
			//	so that the skin is reusable for instanced meshes.
			//	We remove the armature's world matrix from the bone world matrix to obtain the bone local transform
			//	These local bone matrices will only be used for skinning, the actual transform components for the bones
			//	remain unchanged.
			//
			//	This is useful for an other thing too:
			//	If a whole transform tree is transformed by some parent (even gltf import does that to convert from RH to LH space)
			//	then the inverseBindMatrices are not reflected in that because they are not contained in the hierarchy system. 
			//	But this will correct them too.
			XMMATRIX R = XMMatrixInverse(nullptr, XMLoadFloat4x4(&transform.world));

			armature.gpuBoneOffset = skinningAllocator.fetch_add(uint32_t(armature.boneCollection.size() * sizeof(ShaderTransform)));
			ShaderTransform* gpu_dst = (ShaderTransform*)((uint8_t*)skinningDataMapped + armature.gpuBoneOffset);

			if (armature.boneData.size() != armature.boneCollection.size())
			{
				armature.boneData.resize(armature.boneCollection.size());
			}

			XMFLOAT3 _min = XMFLOAT3(FLT_MAX, FLT_MAX, FLT_MAX);
			XMFLOAT3 _max = XMFLOAT3(-FLT_MAX, -FLT_MAX, -FLT_MAX);

			uint32_t boneIndex = 0;
			for (Entity boneEntity : armature.boneCollection)
			{
				const TransformComponent* bone = transforms.GetComponent(boneEntity);
				if (bone == nullptr)
					continue;

				XMMATRIX B = XMLoadFloat4x4(&armature.inverseBindMatrices[boneIndex]);
				XMMATRIX W = XMLoadFloat4x4(&bone->world);
				XMMATRIX M = B * W * R;

				XMFLOAT4X4 mat;
				XMStoreFloat4x4(&mat, M);

				ShaderTransform& shadertransform = armature.boneData[boneIndex];
				shadertransform.Create(mat);
				uint8_t* gpu_bone_dst = (uint8_t*)(gpu_dst + boneIndex);
				if (skinningDataMapped != nullptr && ((size_t)gpu_bone_dst - size_t(skinningDataMapped) + sizeof(ShaderTransform)) <= skinningDataSize)
				{
					std::memcpy(gpu_bone_dst, &shadertransform, sizeof(shadertransform));
				}

				const float bone_radius = 1;
				XMFLOAT3 bonepos = bone->GetPosition();
				AABB boneAABB;
				boneAABB.createFromHalfWidth(bonepos, XMFLOAT3(bone_radius, bone_radius, bone_radius));
				_min = wi::math::Min(_min, boneAABB._min);
				_max = wi::math::Max(_max, boneAABB._max);

				boneIndex++;
			}

			armature.aabb = AABB(_min, _max);
		});
		wi::jobsystem::Dispatch(ctx, (uint32_t)softbodies.GetCount(), 1, [&](wi::jobsystem::JobArgs args) {
			SoftBodyPhysicsComponent& softbody = softbodies[args.jobIndex];
			const uint32_t dataSize = uint32_t(softbody.boneData.size() * sizeof(ShaderTransform));
			softbody.gpuBoneOffset = skinningAllocator.fetch_add(dataSize);
			ShaderTransform* gpu_dst = (ShaderTransform*)((uint8_t*)skinningDataMapped + softbody.gpuBoneOffset);
			if (((size_t)gpu_dst - (size_t)skinningDataMapped + (size_t)dataSize) <= skinningDataSize)
			{
				std::memcpy(gpu_dst, softbody.boneData.data(), dataSize);
			}
		});
	}
	void Scene::RunMeshUpdateSystem(wi::jobsystem::context& ctx)
	{
		gg_anim_meshes_held.store(0, std::memory_order_relaxed);   // GGMAX 3.92
		{
			// GGMAX 3.107 instrument: was this NOT the first scene update of the rendered frame?
			static uint64_t gg_lastUpdateFrame = ~0ull;
			const uint64_t gg_fc = GetDevice()->GetFrameCount();
			if (gg_fc == gg_lastUpdateFrame) gg_skin_sameframe_updates++;
			gg_lastUpdateFrame = gg_fc;
		}
		wi::jobsystem::Dispatch(ctx, (uint32_t)meshes.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			Entity entity = meshes.GetEntity(args.jobIndex);
			MeshComponent& mesh = meshes[args.jobIndex];

			// ★★★ GGMAX 3.92: DO NOT ADVANCE THE PING-PONG ON A FRAME WHOSE SKINNING
			// DISPATCH WAS SKIPPED.
			//
			// so_pos and so_pre are the two halves of ONE streamoutBuffer. The draw below
			// publishes the POST-swap half (vb_pos_wind = mesh.so_pos), and the skinning
			// dispatch WRITES the post-swap half (wiRenderer.cpp:6829). Stock Wicked dispatches
			// every skinned mesh every frame, so the swap is always matched and invisible.
			//
			// GGMAX 3.25's Reduction Scale skips that dispatch for a held armature
			// (wiRenderer.cpp:6811), and the comment there states the false premise outright:
			// "the dispatch would recompute vertices already in the streamout buffer". That is
			// true of ONE buffer. There are two, and the one left alone is not the one being
			// drawn - so a "held" mesh alternated between two poses ONE PERIOD APART, every
			// frame. Lee at scale 100: "flicking between two animation frames rapidly... around
			// 30 times in one second", with the head and feet visibly out of position.
			//
			// ⚠ Worse at EVEN periods: every go-frame then lands on the same parity, so the
			// other half is never rewritten after the reduction engages and freezes at an
			// ancient pose while the written half advances. The gap grows without bound.
			//
			// ★ FOURTH INSTANCE OF A FAMILY THIS ENGINE ALREADY FIXED ONCE: GGMAX 1.37b gated
			// the hair/grass ping-pong for exactly this reason (wiHairParticle.cpp:484-490,
			// "swapping across skipped frames broke write/read parity"). The skinning
			// ping-pong never got the same treatment. ANY double-buffer whose producer can be
			// skipped needs its swap gated on the SAME condition as the producer.
			bool gg_held = gg_anim_armature_held(*this, mesh.armatureID);

			// ★★★ GGMAX 3.107: NEVER HOLD A MESH WHOSE STREAMOUT HAS NEVER BEEN WRITTEN.
			//
			// A hold means "draw the pose already in the buffer". The buffer is created
			// UNINITIALISED (CreateStreamoutRenderData), so until one dispatch has written the
			// half being drawn there is no pose in it - only garbage, which rasterises as
			// polygons splayed across the screen. Lee, tester report #4: placing a Christmas
			// Zombie in the editor showed it "splayed out and corrupt" for a frame or so, every
			// placement. Harness burst: 4 consecutive frames of a sheet from the zombie to the sky.
			//
			// 3.25's first-pose force (gg_anim_posed_once) did not save it, and the reason is
			// the second defect below. The placed zombie's armatures ARE brand new - but placing
			// it deletes the old cursor object, and WickedCall_RemoveObject runs a full
			// Scene::Update(0) (wickedcalls_part0.cpp:2397) BEFORE the frame's real Update(dt).
			// That render-less update gives the new armatures their forced first pose and records
			// them in gg_anim_posed_once, but no render follows it, so no dispatch ever writes
			// the buffer. The real update then sees "posed" and holds them on their normal phase,
			// and the empty buffer is drawn until the next go-frame - up to a whole period.
			// A held armature is ALWAYS already posed (that is what lets the prologue hold it), so a
			// fix keyed on gg_anim_posed_once could never fire - which is exactly why 3.25's force
			// missed this. The guard is keyed on the BUFFER, which is the thing that is actually
			// empty. SET_SKINFRESHGUARD prints firstPosedFramesAgo per event: 0 = posed by a
			// render-less update in the same frame, the mechanism above.
			//
			// Safe to dispatch a held mesh: RunArmatureUpdateSystem uploads every armature's bone
			// matrices every frame, held or not - a held armature's are just unchanged.
			//
			// ★★★ GGMAX 3.107 (2): THE PING-PONG ADVANCES AT MOST ONCE PER RENDERED FRAME.
			//
			// Scene::Update(0) is also run mid-frame by the editor's pick refresh on EVERY frame
			// the mouse or camera moves (WickedCall_UpdateSceneForPick, wickedcalls_part2.cpp:881).
			// Each Update swapped again, but only ONE skinning dispatch follows, in the render. The
			// mid-frame update still reads LAST frame's phase counter (the game publishes it after
			// its logic), so a distant character that went on frame N-1 swapped again in Update(0)
			// - onto the half holding the pose one period older - and the real Update then held it
			// there with no dispatch: an old pose for the whole hold, every period, whenever the
			// mouse moved. The 3.92 two-pose flick, back through a side door.
			// Fixed by deciding from the half the LAST RENDER left (gg_so_base, captured on the
			// first update of a frame): every update in a frame re-derives the same answer from
			// the same base, so the last one before the render - the one the dispatch obeys
			// through gg_skin_held - wins, however many ran.
			// gg_skin_fresh_guard = false restores the pre-3.107 behaviour of BOTH, for A/B.
			if (mesh.so_pos.IsValid() && mesh.so_pre.IsValid())
			{
				if (gg_skin_fresh_guard)
				{
					const uint64_t gg_fc = GetDevice()->GetFrameCount();
					if (mesh.gg_so_frame != gg_fc)
					{
						mesh.gg_so_frame = gg_fc;
						mesh.gg_so_base = mesh.gg_so_bit(mesh.so_pos);
					}
					// (1) a hold draws the base half - refuse it if no dispatch ever wrote that half
					if (gg_held && (mesh.gg_so_written & mesh.gg_so_base) == 0)
					{
						gg_skin_fresh_note(entity, mesh.armatureID);
						gg_held = false;
					}
					// (2) held = stay on the base half; advancing = the other half, which the dispatch
					// is about to write
					const uint8_t gg_want = gg_held ? mesh.gg_so_base : (uint8_t)(3 - mesh.gg_so_base);
					if (mesh.gg_so_bit(mesh.so_pos) != gg_want)
					{
						std::swap(mesh.so_pos, mesh.so_pre);
					}
				}
				else
				{
					// pre-3.107: count the event, keep the hold, swap on every update
					if (gg_held && (mesh.gg_so_written & mesh.gg_so_bit(mesh.so_pos)) == 0)
					{
						gg_skin_fresh_note(entity, mesh.armatureID);
					}
					if (!gg_held)
					{
						std::swap(mesh.so_pos, mesh.so_pre);
					}
				}
			}
			mesh.gg_skin_held = gg_held;
			if (gg_held) gg_anim_meshes_held.fetch_add(1, std::memory_order_relaxed);

			mesh._flags &= ~MeshComponent::TLAS_FORCE_DOUBLE_SIDED;

			mesh.active_morph_count = 0;
			if (skinningDataMapped != nullptr && !mesh.morph_targets.empty())
			{
				mesh.morphGPUOffset = skinningAllocator.fetch_add(uint32_t(mesh.morph_targets.size() * sizeof(MorphTargetGPU)));
				MorphTargetGPU* gpu_dst = (MorphTargetGPU*)((uint8_t*)skinningDataMapped + mesh.morphGPUOffset);
				for (const MeshComponent::MorphTarget& morph : mesh.morph_targets)
				{
					if (morph.weight > 0)
					{
						MorphTargetGPU morph_target_gpu = {};
						morph_target_gpu.weight = morph.weight;
						morph_target_gpu.offset_pos = (uint)morph.offset_pos;
						morph_target_gpu.offset_nor = (uint)morph.offset_nor;
						morph_target_gpu.offset_tan = ~0u;
						std::memcpy(gpu_dst + mesh.active_morph_count, &morph_target_gpu, sizeof(morph_target_gpu));
						mesh.active_morph_count++;
					}
				}
			}

			if (geometryArrayMapped != nullptr)
			{
				ShaderGeometry geometry = shader_geometry_null;
				geometry.ib = mesh.ib.descriptor_srv;
				geometry.ib_reorder = mesh.ib_reorder.descriptor_srv;
				if (mesh.so_pos.IsValid())
				{
					geometry.vb_pos_wind = mesh.so_pos.descriptor_srv;
				}
				else
				{
					geometry.vb_pos_wind = mesh.vb_pos_wind.descriptor_srv;
				}
				if (mesh.so_nor.IsValid())
				{
					geometry.vb_nor = mesh.so_nor.descriptor_srv;
				}
				else
				{
					geometry.vb_nor = mesh.vb_nor.descriptor_srv;
				}
				if (mesh.so_tan.IsValid() && !wi::renderer::gg_force_bindpose_tangents)
				{
					geometry.vb_tan = mesh.so_tan.descriptor_srv;
				}
				else
				{
					// GGMAX 1.62c: harness SET_BINDPOSE_TAN — route raster tangents to the
					// BIND-POSE buffer, bypassing the skinned streamout. Discriminator for the
					// per-load "tangent w coin-flip" affliction: if the flip dies here, the
					// poisoned stage is the so_tan streamout content; if it persists, the
					// consumer path. (Bind-pose tangents on an animated mesh = mild static
					// mis-orientation, acceptable for a diagnostic lever.)
					geometry.vb_tan = mesh.vb_tan.descriptor_srv;
				}
				geometry.vb_col = mesh.vb_col.descriptor_srv;
				geometry.vb_uvs = mesh.vb_uvs.descriptor_srv;
				geometry.vb_atl = mesh.vb_atl.descriptor_srv;
				// GGMAX 3.92: a held mesh did not swap, so so_pre names the half from BEFORE the last
				// dispatch - a stale pose, which would read as a large constant vertex velocity on a
				// character that is not moving. Point previous at current instead: zero motion, which
				// is the truth for a held pose. Same follow-on as GGMAX 1.37d for the hair ping-pong.
				// GGMAX 3.107: likewise a previous half no dispatch has written yet (the first frame of
				// a fresh buffer) is garbage - report zero motion rather than a random velocity.
				geometry.vb_pre = (gg_held || (mesh.gg_so_written & mesh.gg_so_bit(mesh.so_pre)) == 0) ?
					mesh.so_pos.descriptor_srv : mesh.so_pre.descriptor_srv;
				if (wi::renderer::IsMeshShaderAllowed())
				{
					geometry.vb_clu = mesh.vb_clu.descriptor_srv;
					geometry.vb_bou = mesh.vb_bou.descriptor_srv;
				}
				geometry.aabb_min = mesh.aabb._min;
				geometry.aabb_max = mesh.aabb._max;
				geometry.tessellation_factor = mesh.tessellationFactor;
				geometry.uv_range_min = mesh.uv_range_min;
				geometry.uv_range_max = mesh.uv_range_max;

				const ImpostorComponent* impostor = impostors.GetComponent(entity);
				if (impostor != nullptr && impostor->textureIndex >= 0)
				{
					geometry.impostorSliceOffset = impostor->textureIndex * impostorCaptureAngles * 3;
				}

				if (mesh.IsDoubleSided())
				{
					geometry.flags |= SHADERMESH_FLAG_DOUBLE_SIDED;
				}

				mesh.meshletCount = 0;

				uint32_t subsetIndex = 0;
				for (auto& subset : mesh.subsets)
				{
					if (mesh.IsDoubleSided())
					{
						subset.flags |= MeshComponent::MESH_SUBSET_DOUBLESIDED;
					}
					const MaterialComponent* material = materials.GetComponent(subset.materialID);
					if (material != nullptr)
					{
						subset.materialIndex = (uint32_t)materials.GetIndex(subset.materialID);
						if (material->IsDoubleSided())
						{
							subset.flags |= MeshComponent::MESH_SUBSET_DOUBLESIDED;
						}
					}
					else
					{
						subset.materialIndex = 0;
					}

					ShaderGeometry subsetGeometry = geometry;
					subsetGeometry.indexOffset = subset.indexOffset;
					subsetGeometry.indexCount = subset.indexCount;
					subsetGeometry.materialIndex = subset.materialIndex;
					if (wi::renderer::IsMeshShaderAllowed() && subsetIndex < mesh.cluster_ranges.size())
					{
						subsetGeometry.meshletOffset = mesh.cluster_ranges[subsetIndex].clusterOffset;
						subsetGeometry.meshletCount = mesh.cluster_ranges[subsetIndex].clusterCount;
					}
					else
					{
						subsetGeometry.meshletOffset = mesh.meshletCount;
						subsetGeometry.meshletCount = triangle_count_to_meshlet_count(subset.indexCount / 3u);
					}
					mesh.meshletCount += subsetGeometry.meshletCount;
					if (material != nullptr && material->IsDoubleSided())
					{
						subsetGeometry.flags |= SHADERMESH_FLAG_DOUBLE_SIDED;
					}
					std::memcpy(geometryArrayMapped + mesh.geometryOffset + subsetIndex, &subsetGeometry, sizeof(subsetGeometry));
					subsetIndex++;
				}
			}

			if (TLAS_instancesMapped != nullptr) // check TLAS, to know if we need to care about BLAS
			{
				if (mesh.BLASes.empty() || !mesh.BLASes[0].IsValid())
				{
					mesh.CreateRaytracingRenderData();
				}

				const uint32_t lod_count = mesh.GetLODCount();
				assert(uint32_t(mesh.BLASes.size()) == lod_count);
				for (uint32_t lod = 0; lod < lod_count; ++lod)
				{
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh.GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh.subsets[subsetIndex];
						if (materials.GetCount() <= subset.materialIndex)
							continue;
						const MaterialComponent& material = materials[subset.materialIndex];

						const uint32_t geometry_index = subsetIndex - first_subset;
						auto& geometry = mesh.BLASes[lod].desc.bottom_level.geometries[geometry_index];
						uint32_t flags = geometry.flags;
						if (material.IsAlphaTestEnabled() || (material.GetFilterMask() & FILTER_TRANSPARENT) || !material.IsCastingShadow())
						{
							geometry.flags &= ~RaytracingAccelerationStructureDesc::BottomLevel::Geometry::FLAG_OPAQUE;
						}
						else
						{
							geometry.flags = RaytracingAccelerationStructureDesc::BottomLevel::Geometry::FLAG_OPAQUE;
						}
						if (flags != geometry.flags)
						{
							mesh.BLAS_state = MeshComponent::BLAS_STATE_NEEDS_REBUILD;
						}
						if (mesh.streamoutBuffer.IsValid())
						{
							if (mesh.BLAS_state != MeshComponent::BLAS_STATE_NEEDS_REBUILD)
							{
								// refit if it doesn't need full rebuild:
								mesh.BLAS_state = MeshComponent::BLAS_STATE_NEEDS_REFIT;
							}
							geometry.triangles.vertex_buffer = mesh.streamoutBuffer;
							geometry.triangles.vertex_byte_offset = mesh.so_pos.offset;
						}
						if (material.IsDoubleSided())
						{
							mesh._flags |= MeshComponent::TLAS_FORCE_DOUBLE_SIDED;
						}
					}
				}
			}

		});
	}
	// GGMAX 1.69: feedback-chain probe — materials whose GPU streaming feedback word was nonzero
	std::atomic<unsigned long long> gg_dbg_stream_fb_hits{ 0 };

	void Scene::RunMaterialUpdateSystem(wi::jobsystem::context& ctx)
	{
		wi::jobsystem::Dispatch(ctx, (uint32_t)materials.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			MaterialComponent& material = materials[args.jobIndex];
			Entity entity = materials.GetEntity(args.jobIndex);
			const LayerComponent* layer = layers.GetComponent(entity);
			if (layer != nullptr)
			{
				material.layerMask = layer->layerMask;
			}

			material.texAnimElapsedTime += dt * material.texAnimFrameRate;
			if (material.texAnimElapsedTime >= 1.0f)
			{
				material.texMulAdd.z = fmodf(material.texMulAdd.z + material.texAnimDirection.x, 1);
				material.texMulAdd.w = fmodf(material.texMulAdd.w + material.texAnimDirection.y, 1);
				material.texAnimElapsedTime = 0.0f;

				material.SetDirty();
			}

			material.engineStencilRef = STENCILREF_DEFAULT;
			if (material.IsCustomShader())
			{
				if (material.IsOutlineEnabled())
				{
					material.engineStencilRef = STENCILREF_CUSTOMSHADER_OUTLINE;
				}
				else
				{
					material.engineStencilRef = STENCILREF_CUSTOMSHADER;
				}
			}
			else if (material.IsOutlineEnabled())
			{
				material.engineStencilRef = STENCILREF_OUTLINE;
			}

			const bool gg_was_dirty = material.IsDirty(); // GGMAX 1.41: capture before the clear
			if (material.IsDirty())
			{
				material.SetDirty(false);
			}

			GraphicsDevice* device = GetDevice();
			if (material.sampler_descriptor < 0)
			{
				material.cached_wrapSampler = device->GetDescriptorIndex(wi::renderer::GetSampler(wi::enums::SAMPLER_OBJECTSHADER));
			}
			else
			{
				material.cached_wrapSampler = material.sampler_descriptor;
			}
			material.cached_clampSampler = device->GetDescriptorIndex(wi::renderer::GetSampler(wi::enums::SAMPLER_OBJECTSHADER_CLAMP));

			// GGMAX 1.41: recompose the ShaderMaterial only when something could have changed —
			// dirty flag, texture-streaming descriptor epoch move, per-material staggered
			// heartbeat (insurance for direct field writes that skip SetDirty), or attachments
			// that overwrite slots after composition. Otherwise memcpy the cached composition
			// into the (per-frame cycled) mapped array — the mapped write itself must ALWAYS
			// happen because the upload buffer cycles.
			const uint32_t gg_epoch = wi::resourcemanager::gg_streaming_descriptor_epoch.load(std::memory_order_relaxed);
			const uint32_t gg_frame = (uint32_t)device->GetFrameCount();
			const bool gg_heartbeat = ((args.jobIndex ^ gg_frame) & 63u) == 0;
			const bool gg_has_attachment = (videos.GetComponent(entity) != nullptr) || (material.cameraSource != INVALID_ENTITY);
			if (!gg_material_cache || gg_was_dirty || !material.gg_shader_cache_valid ||
				material.gg_shader_cache_epoch != gg_epoch || gg_heartbeat || gg_has_attachment)
			{
				material.WriteShaderMaterial(&material.gg_shader_cache);
				material.gg_shader_cache_valid = true;
				material.gg_shader_cache_epoch = gg_epoch;
			}
			std::memcpy(materialArrayMapped + args.jobIndex, &material.gg_shader_cache, sizeof(ShaderMaterial));

			const VideoComponent* video = videos.GetComponent(entity);
			if (video != nullptr)
			{
				// Video attachment will overwrite texture slots on shader side:
				Texture videoTexture = video->videoinstance.GetCurrentFrameTexture();
				int descriptor = GetDevice()->GetDescriptorIndex(&videoTexture, SubresourceType::SRV, video->videoinstance.GetCurrentFrameTextureSRGBSubresource());
				material.WriteShaderTextureSlot(materialArrayMapped + args.jobIndex, BASECOLORMAP, descriptor);
				material.WriteShaderTextureSlot(materialArrayMapped + args.jobIndex, EMISSIVEMAP, descriptor);
			}

			if (material.cameraSource != INVALID_ENTITY)
			{
				const CameraComponent* camera = cameras.GetComponent(material.cameraSource);
				if (camera != nullptr && camera->render_to_texture.rendertarget_render.IsValid())
				{
					// Camera attachment will overwrite texture slots on shader side:
					int descriptor = GetDevice()->GetDescriptorIndex(&camera->render_to_texture.rendertarget_render, SubresourceType::SRV);
					material.WriteShaderTextureSlot(materialArrayMapped + args.jobIndex, BASECOLORMAP, descriptor);
					material.WriteShaderTextureSlot(materialArrayMapped + args.jobIndex, EMISSIVEMAP, descriptor);
				}
			}

			if (textureStreamingFeedbackMapped != nullptr)
			{
				const uint32_t request_packed = textureStreamingFeedbackMapped[args.jobIndex];
				if (request_packed != 0)
				{
					gg_dbg_stream_fb_hits.fetch_add(1, std::memory_order_relaxed); // GGMAX 1.69
					const uint32_t request_uvset0 = request_packed & 0xFFFF;
					const uint32_t request_uvset1 = (request_packed >> 16u) & 0xFFFF;
					for (auto& slot : material.textures)
					{
						if (slot.resource.IsValid())
						{
							slot.resource.StreamingRequestResolution(slot.uvset == 0 ? request_uvset0 : request_uvset1);
						}
					}
				}
			}

		});
	}
	void Scene::RunImpostorUpdateSystem(wi::jobsystem::context& ctx)
	{
		if (instanceArrayMapped == nullptr)
			return;

		if (impostors.GetCount() > 0 && !impostorArray.IsValid())
		{
			GraphicsDevice* device = wi::graphics::GetDevice();

			TextureDesc desc;
			desc.width = impostorTextureDim;
			desc.height = impostorTextureDim;

			desc.sample_count = 8;
			desc.bind_flags = BindFlag::DEPTH_STENCIL;
			desc.format = Format::D16_UNORM;
			desc.layout = ResourceState::DEPTHSTENCIL;
			desc.misc_flags = ResourceMiscFlag::TRANSIENT_ATTACHMENT;
			device->CreateTexture(&desc, nullptr, &impostorDepthStencil);
			device->SetName(&impostorDepthStencil, "impostorDepthStencil");

			desc.bind_flags = BindFlag::RENDER_TARGET;
			desc.layout = ResourceState::RENDERTARGET;
			desc.misc_flags = ResourceMiscFlag::TRANSIENT_ATTACHMENT;

			desc.format = Format::R8G8B8A8_UNORM;
			device->CreateTexture(&desc, nullptr, &impostorRenderTarget_Albedo_MSAA);
			device->SetName(&impostorRenderTarget_Albedo_MSAA, "impostorRenderTarget_Albedo_MSAA");
			desc.format = Format::R11G11B10_FLOAT;
			device->CreateTexture(&desc, nullptr, &impostorRenderTarget_Normal_MSAA);
			device->SetName(&impostorRenderTarget_Normal_MSAA, "impostorRenderTarget_Normal_MSAA");
			desc.format = Format::R8G8B8A8_UNORM;
			device->CreateTexture(&desc, nullptr, &impostorRenderTarget_Surface_MSAA);
			device->SetName(&impostorRenderTarget_Surface_MSAA, "impostorRenderTarget_Surface_MSAA");

			desc.sample_count = 1;
			desc.misc_flags = ResourceMiscFlag::NONE;
			desc.layout = ResourceState::SHADER_RESOURCE;

			desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::RENDER_TARGET; // Note: RenderTarget required for MSAA resolve dest [PS5]
			desc.format = Format::R8G8B8A8_UNORM;
			device->CreateTexture(&desc, nullptr, &impostorRenderTarget_Albedo);
			device->SetName(&impostorRenderTarget_Albedo, "impostorRenderTarget_Albedo");
			desc.format = Format::R11G11B10_FLOAT;
			device->CreateTexture(&desc, nullptr, &impostorRenderTarget_Normal);
			device->SetName(&impostorRenderTarget_Normal, "impostorRenderTarget_Normal");
			desc.format = Format::R8G8B8A8_UNORM;
			device->CreateTexture(&desc, nullptr, &impostorRenderTarget_Surface);
			device->SetName(&impostorRenderTarget_Surface, "impostorRenderTarget_Surface");

			desc.format = Format::BC3_UNORM;
			desc.bind_flags = BindFlag::SHADER_RESOURCE;
			desc.layout = ResourceState::SHADER_RESOURCE;
			desc.misc_flags = ResourceMiscFlag::NONE;
			desc.array_size = maxImpostorCount * impostorCaptureAngles * 3;
			device->CreateTexture(&desc, nullptr, &impostorArray);
			device->SetName(&impostorArray, "impostorArray");

			std::string info;
			info += "Created impostor array with " + std::to_string(maxImpostorCount) + " max impostors";
			info += "\n\tResolution (width * height * angles * properties * capacity) = " + std::to_string(impostorTextureDim) + " * " + std::to_string(impostorTextureDim) + " * " + std::to_string(impostorCaptureAngles) + " * 3 * " + std::to_string(maxImpostorCount);
			info += "\n\tRender Sample count = " + std::to_string(impostorRenderTarget_Albedo_MSAA.desc.sample_count);
			info += "\n\tRender Format Albedo = ";
			info += GetFormatString(impostorRenderTarget_Albedo.desc.format);
			info += "\n\tRender Format Normal = ";
			info += GetFormatString(impostorRenderTarget_Normal.desc.format);
			info += "\n\tRender Format Surface = ";
			info += GetFormatString(impostorRenderTarget_Surface.desc.format);
			info += "\n\tDepth Format = ";
			info += GetFormatString(impostorDepthStencil.desc.format);
			info += "\n\tSampled Format = ";
			info += GetFormatString(impostorArray.desc.format);
			size_t total_size = 0;
			total_size += ComputeTextureMemorySizeInBytes(impostorArray.desc);
			total_size += ComputeTextureMemorySizeInBytes(impostorDepthStencil.desc);
			total_size += ComputeTextureMemorySizeInBytes(impostorRenderTarget_Albedo.desc);
			total_size += ComputeTextureMemorySizeInBytes(impostorRenderTarget_Surface.desc);
			total_size += ComputeTextureMemorySizeInBytes(impostorRenderTarget_Normal.desc);
			total_size += ComputeTextureMemorySizeInBytes(impostorRenderTarget_Albedo_MSAA.desc);
			total_size += ComputeTextureMemorySizeInBytes(impostorRenderTarget_Surface_MSAA.desc);
			total_size += ComputeTextureMemorySizeInBytes(impostorRenderTarget_Normal_MSAA.desc);
			info += "\n\tMemory = " + wi::helper::GetMemorySizeText(total_size) + "\n";
			wi::backlog::post(info);
		}

		// reconstruct impostor array status:
		bool impostorTaken[maxImpostorCount] = {};
		for (size_t i = 0; i < impostors.GetCount(); ++i)
		{
			ImpostorComponent& impostor = impostors[i];
			if (impostor.textureIndex >= 0 && impostor.textureIndex < maxImpostorCount)
			{
				impostorTaken[impostor.textureIndex] = true;
			}
			else
			{
				impostor.textureIndex = -1;
			}
		}

		for (size_t i = 0; i < impostors.GetCount(); ++i)
		{
			ImpostorComponent& impostor = impostors[i];

			if (impostor.IsDirty())
			{
				impostor.SetDirty(false);
				impostor.render_dirty = true;
			}

			if (impostor.render_dirty && impostor.textureIndex < 0)
			{
				// need to take a free impostor texture slot:
				for (int i = 0; i < arraysize(impostorTaken); ++i)
				{
					if (impostorTaken[i] == false)
					{
						impostorTaken[i] = true;
						impostor.textureIndex = i;
						break;
					}
				}
			}
		}

		if (impostors.GetCount() > 0)
		{
			ShaderMaterial material;
			material.init();
			material.shaderType_meshblend = 0xFFFF;
			std::memcpy(materialArrayMapped + impostorMaterialOffset, &material, sizeof(material));

			ShaderGeometry geometry = shader_geometry_null;
			geometry.meshletCount = triangle_count_to_meshlet_count(uint32_t(objects.GetCount()) * 2);
			geometry.meshletOffset = 0; // local meshlet offset
			geometry.ib = impostor_ib_format == Format::R32_UINT ? impostor_ib32.descriptor_srv : impostor_ib16.descriptor_srv;
			geometry.vb_pos_wind = impostor_vb_pos.descriptor_srv;
			geometry.vb_nor = impostor_vb_nor.descriptor_srv;
			geometry.materialIndex = impostorMaterialOffset;
			std::memcpy(geometryArrayMapped + impostorGeometryOffset, &geometry, sizeof(geometry));

			ShaderMeshInstance inst = shader_mesh_instance_null;
			inst.geometryOffset = impostorGeometryOffset;
			inst.geometryCount = 1;
			inst.baseGeometryOffset = inst.geometryOffset;
			inst.baseGeometryCount = inst.geometryCount;
			inst.meshletOffset = meshletAllocator.fetch_add(geometry.meshletCount, std::memory_order_relaxed); // global meshlet offset
			std::memcpy(instanceArrayMapped + impostorInstanceOffset, &inst, sizeof(inst));
		}
	}
	// GGMAX BR-0048 follow-up (Lee 2026-11-25: ONE frame of the old blotch when a distant mountain chunk's LOD pops): with
	// Delayed Shadows the far sun cascades refresh every 2nd decision and keep last frame's depth in between, so a terrain
	// chunk whose LOD stepped on a skip frame was drawn against its OLD LOD's shadow for that frame. On a frame whose coming
	// decision will skip them, a shadow-casting terrain chunk keeps its current LOD; the step lands on the next refresh
	// frame (1 frame late on desktop, up to 3 on Laptop). Set on the main thread before the dispatch below (its jobs outlive
	// this function, so no locals); gg_lod_seen[index] = the entity LOD-selected at that index before, so a NEW chunk (lod
	// still 0) is never held. Only terrain entries are written. wi::renderer::gg_terrain_lod_hold = the switch.
	static bool gg_hold_terrain_lod_now = false;
	static wi::vector<wi::ecs::Entity> gg_lod_seen;

	void Scene::RunObjectUpdateSystem(wi::jobsystem::context& ctx)
	{
		// (not on a frame a detail mesh changed: wiTerrain ran earlier in this Scene::Update and the far group refreshes with
		// it anyway - and a held LOD must not outlive a swap to a mesh with fewer LODs - review 2026-11-25)
		gg_hold_terrain_lod_now = wi::renderer::gg_terrain_lod_hold && wi::renderer::gg_terrain_shadow_view_lod
			&& wi::renderer::gg_terrain_caster_change.load() == 0
			&& wi::renderer::GG_DelayedShadowFarGroupWillSkip();
		if (gg_lod_seen.size() < objects.GetCount())
			gg_lod_seen.resize(objects.GetCount(), INVALID_ENTITY);

		aabb_objects.resize(objects.GetCount());
		matrix_objects.resize(objects.GetCount());
		matrix_objects_prev.resize(objects.GetCount());
		occlusion_results_objects.resize(objects.GetCount());

		// GGMAX 3.185: start over when the object count changes or replaced ranges have doubled the list
		if (gg_meshlet_ranges.size() != objects.GetCount() || (gg_meshlet_packed != 0 && gg_meshlet_end.load() > gg_meshlet_packed * 2 + 65536))
		{
			gg_meshlet_ranges.clear();
			gg_meshlet_ranges.resize(objects.GetCount());
			gg_meshlet_end.store(0u);
			gg_meshlet_packed = 0;
		}
		else if (gg_meshlet_packed == 0)
		{
			gg_meshlet_packed = gg_meshlet_end.load(); // the frame after a full hand out
		}
		meshletAllocator.store(gg_meshlet_end.load()); // hair, emitters and new ranges come after the kept ones

		parallel_bounds.clear();
		parallel_bounds.resize((size_t)wi::jobsystem::DispatchGroupCount((uint32_t)objects.GetCount(), small_subtask_groupsize));
		
		wi::jobsystem::Dispatch(ctx, (uint32_t)objects.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			Entity entity = objects.GetEntity(args.jobIndex);
			ObjectComponent& object = objects[args.jobIndex];
			AABB& aabb = aabb_objects[args.jobIndex];
			GraphicsDevice* device = wi::graphics::GetDevice();

			// Update occlusion culling status:
			OcclusionResult& occlusion_result = occlusion_results_objects[args.jobIndex];
			if (!wi::renderer::GetFreezeCullingCameraEnabled())
			{
				occlusion_result.occlusionHistory <<= 1u; // advance history by 1 frame
				int query_id = occlusion_result.occlusionQueries[queryheap_idx];
				if (queryResultBuffer[queryheap_idx].mapped_data != nullptr && query_id >= 0)
				{
					uint64_t visible = ((uint64_t*)queryResultBuffer[queryheap_idx].mapped_data)[query_id];
					if (visible)
					{
						occlusion_result.occlusionHistory |= 1; // visible
						if (occlusion_result.gg_seen < 255) occlusion_result.gg_seen++; // GGMAX 3.185
						if (gg_occlusion_instrument && occlusion_result.gg_culled_at_query[queryheap_idx])
						{
							gg_occlusion_pops.fetch_add(1, std::memory_order_relaxed); // GGMAX BR-0046 instrument
						}
					}
					else
					{
						occlusion_result.gg_seen = 0; // GGMAX 3.185
					}
				}
				else
				{
					occlusion_result.occlusionHistory |= 1; // visible
					if (!occlusion_result.gg_query_skipped[queryheap_idx]) occlusion_result.gg_seen = 0; // GGMAX 3.185: was out of view
				}
			}
			occlusion_result.occlusionQueries[queryheap_idx] = -1; // invalidate query
			occlusion_result.gg_culled_at_query[queryheap_idx] = false; // GGMAX BR-0046 instrument
			occlusion_result.gg_query_skipped[queryheap_idx] = false; // GGMAX 3.185

			const LayerComponent* layer = layers.GetComponent(entity);
			uint32_t layerMask;
			if (layer == nullptr)
			{
				layerMask = ~0;
			}
			else
			{
				layerMask = layer->GetLayerMask();
			}

			aabb = AABB();
			object.filterMaskDynamic = 0;
			object.sort_bits = {};
			object.SetDynamic(false);
			object.SetRequestPlanarReflection(false);
			object.fadeDistance = object.draw_distance;
			object.mesh_blend_required = false;

			if (object.meshID != INVALID_ENTITY && meshes.Contains(object.meshID) && transforms.Contains(entity))
			{
				// These will only be valid for a single frame:
				object.mesh_index = (uint32_t)meshes.GetIndex(object.meshID);
				// GGMAX PROTOTYPE (BR-0009 round 7): a terrain chunk near the camera DRAWS its detail mesh (wiTerrain.cpp
				// gg_UpdateDetailMeshes). Only mesh_index (the renderer's mesh) swaps; meshID - what picks and the game's
				// chunk passes read - stays the chunk grid. Read-only here (the map is written in Generation_Update, earlier
				// in Scene::Update on the main thread).
				if (!gg_detail_render_mesh.empty())
				{
					auto gg_dr = gg_detail_render_mesh.find(entity);
					if (gg_dr != gg_detail_render_mesh.end() && meshes.Contains(gg_dr->second))
						object.mesh_index = (uint32_t)meshes.GetIndex(gg_dr->second);
				}
				const MeshComponent& mesh = meshes[object.mesh_index];

				// GGMAX PROTOTYPE (BR-0009 round 7): the wetmap is one value per DRAWN vertex - recreate it when the drawn
				// mesh's vertex count changes (detail <-> chunk mesh), or the wetmap pass would index past its end.
				if (object.IsWetmapEnabled() && object.wetmap.IsValid() && object.wetmap.desc.size != mesh.vertex_positions.size() * sizeof(uint16_t))
					object.wetmap = {};
				if (object.IsWetmapEnabled() && !object.wetmap.IsValid())
				{
					GPUBufferDesc desc;
					desc.size = mesh.vertex_positions.size() * sizeof(uint16_t);
					desc.format = Format::R16_UNORM;
					desc.bind_flags = BindFlag::SHADER_RESOURCE | BindFlag::UNORDERED_ACCESS;
					device->CreateBuffer(&desc, nullptr, &object.wetmap);
					device->SetName(&object.wetmap, "wetmap");
					object.wetmap_cleared = false;
					object.gg_wetmap_latched = false; // GGMAX 3.159: a fresh (zeroed) wetmap has never been wet
					object.gg_wetmap_deep_updates = 0;
					object.gg_wetmap_updates = 0;     // GGMAX 3.175
					object.gg_wetmap_pending_dt = 0;
				}
				else if(!object.IsWetmapEnabled() && object.wetmap.IsValid())
				{
					object.wetmap = {};
				}

				const TransformComponent& transform = *transforms.GetComponent(entity);

				XMMATRIX W = XMLoadFloat4x4(&transform.world);
				aabb = mesh.aabb.transform(W);

				if (mesh.IsSkinned() || mesh.IsDynamic())
				{
					object.SetDynamic(true);
					const ArmatureComponent* armature = armatures.GetComponent(mesh.armatureID);
					if (armature != nullptr)
					{
						aabb = AABB::Merge(aabb, armature->aabb);
					}
				}

				ImpostorComponent* impostor = impostors.GetComponent(object.meshID);
				if (impostor != nullptr)
				{
					object.fadeDistance = std::min(object.fadeDistance, impostor->swapInDistance);
				}

				SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				if (softbody != nullptr)
				{
					if (wi::physics::IsEnabled())
					{
						// this will be registered as soft body in the next physics update
						softbody->_flags |= SoftBodyPhysicsComponent::SAFE_TO_REGISTER;

						// soft body manipulated with the object matrix
						softbody->worldMatrix = transform.world;
					}

					if (softbody->physicsobject != nullptr)
					{
						// simulation aabb will be used for soft bodies
						aabb = softbody->aabb;

						// soft bodies have no transform, their vertices are simulated in world space
						W = XMMatrixIdentity();
					}
				}

				object.center = aabb.getCenter();
				object.radius = aabb.getRadius();

				// LOD select:
				if (mesh.subsets_per_lod > 0)
				{
					const uint32_t gg_lod_new = ComputeObjectLODForView(object, aabb, mesh, camera.GetViewProjection());
					const bool gg_terrain = (object.GetFilterMask() & FILTER_TERRAIN) != 0; // GGMAX BR-0048 follow-up (above)
					if (gg_hold_terrain_lod_now && gg_terrain && gg_lod_new != object.lod && object.IsCastingShadow()
						&& object.lod < mesh.GetLODCount() // never hold an LOD the drawn mesh does not have (BLAS index)
						&& args.jobIndex < gg_lod_seen.size() && gg_lod_seen[args.jobIndex] == entity)
					{
						wi::renderer::gg_terrain_lod_held.fetch_add(1); // drawn at its old LOD one more frame
					}
					else
					{
						object.lod = gg_lod_new;
					}
					if (gg_terrain && args.jobIndex < gg_lod_seen.size())
						gg_lod_seen[args.jobIndex] = entity;
				}

				union SortBits
				{
					struct
					{
						uint32_t shadertype : 6; // max 64 shader types
						uint32_t blendmode : 3; // max 8 blendmodes
						uint32_t doublesided : 1;	// bool
						uint32_t tessellation : 1;	// bool
						uint32_t alphatest : 1;		// bool
						uint32_t customshader : 8;
						uint32_t sort_priority : 4;
						uint32_t unused : 8;
					} bits;
					uint32_t value;
				} sort_bits;
				static_assert(sizeof(SortBits) == sizeof(uint32_t));

				sort_bits.bits.tessellation = mesh.GetTessellationFactor() > 0;
				sort_bits.bits.doublesided = mesh.IsDoubleSided();
				sort_bits.bits.sort_priority = object.sort_priority;

				uint32_t first_subset = 0;
				uint32_t last_subset = 0;
				mesh.GetLODSubsetRange(object.lod, first_subset, last_subset);
				for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
				{
					const MeshComponent::MeshSubset& subset = mesh.subsets[subsetIndex];
					const MaterialComponent* material = materials.GetComponent(subset.materialID);

					if (material != nullptr)
					{
						object.filterMaskDynamic |= material->GetFilterMask();

						if (material->HasPlanarReflection())
						{
							object.SetRequestPlanarReflection(true);
						}

						if (material->GetMeshBlend() > 0)
						{
							object.mesh_blend_required = true;
						}

						sort_bits.bits.shadertype |= 1 << material->shaderType;
						sort_bits.bits.blendmode |= 1 << material->GetBlendMode();
						sort_bits.bits.doublesided |= material->IsDoubleSided();
						sort_bits.bits.alphatest |= material->IsAlphaTestEnabled();

						int customshader = material->GetCustomShaderID();
						if (customshader >= 0)
						{
							sort_bits.bits.customshader |= 1 << customshader;
						}
					}
				}

				object.sort_bits = sort_bits.value;

				//// Correction matrix for mesh normals with non-uniform object scaling:
				//XMMATRIX worldMatrixInverseTranspose = XMMatrixTranspose(XMMatrixInverse(nullptr, W));
				//XMFLOAT4X4 transformNormal;
				//XMStoreFloat4x4(&transformNormal, worldMatrixInverseTranspose);

				// Create GPU instance data:
				ShaderMeshInstance inst = shader_mesh_instance_null;
				XMFLOAT4X4 worldMatrixPrev = matrix_objects[args.jobIndex];
				matrix_objects_prev[args.jobIndex] = worldMatrixPrev;
				XMStoreFloat4x4(matrix_objects.data() + args.jobIndex, W);
				XMFLOAT4X4 worldMatrix = matrix_objects[args.jobIndex];

				inst.transformRaw.Create(worldMatrix);
				if (IsFormatUnorm(mesh.position_format) && !mesh.so_pos.IsValid())
				{
					// The UNORM correction is only done for the GPU data!
					XMMATRIX R = mesh.aabb.getUnormRemapMatrix();
					XMStoreFloat4x4(&worldMatrix, R * W);
					XMStoreFloat4x4(&worldMatrixPrev, R * XMLoadFloat4x4(&worldMatrixPrev));
				}
				inst.transform.Create(worldMatrix);
				inst.transformPrev.Create(worldMatrixPrev);

				// GGMAX 1.38: only the scale MAGNITUDE is consumed here — basis row lengths give it
				// without the full quaternion-extracting XMMatrixDecompose (which ran per object per
				// frame). Row lengths equal |scale| for any TRS matrix, including negative
				// determinants where XMMatrixDecompose outright fails.
				const float gg_sx = XMVectorGetX(XMVector3Length(W.r[0]));
				const float gg_sy = XMVectorGetX(XMVector3Length(W.r[1]));
				const float gg_sz = XMVectorGetX(XMVector3Length(W.r[2]));
				float size = std::max(gg_sx, std::max(gg_sy, gg_sz));

				if (object.lightmap.IsValid())
				{
					inst.lightmap = device->GetDescriptorIndex(&object.lightmap, SubresourceType::SRV);
				}
				inst.uid = entity;
				inst.layerMask = layerMask;
				inst.color = wi::math::pack_half4(object.color);
				inst.emissive = wi::math::pack_half3(XMFLOAT3(object.emissiveColor.x * object.emissiveColor.w, object.emissiveColor.y * object.emissiveColor.w, object.emissiveColor.z * object.emissiveColor.w));
				inst.baseGeometryOffset = mesh.geometryOffset;
				inst.baseGeometryCount = (uint)mesh.subsets.size();
				inst.geometryOffset = inst.baseGeometryOffset + first_subset;
				inst.geometryCount = last_subset - first_subset;
				{
					GGKeptRange& gg_range = gg_meshlet_ranges[args.jobIndex]; // GGMAX 3.185
					if (gg_range.count != mesh.meshletCount)
					{
						gg_range.offset = meshletAllocator.fetch_add(mesh.meshletCount, std::memory_order_relaxed);
						gg_range.count = mesh.meshletCount;
						const uint32_t end = gg_range.offset + gg_range.count;
						uint32_t old = gg_meshlet_end.load(std::memory_order_relaxed);
						while (old < end && !gg_meshlet_end.compare_exchange_weak(old, end, std::memory_order_relaxed)) {}
					}
					inst.meshletOffset = gg_range.offset;
				}
				inst.fadeDistance = object.fadeDistance;
				inst.center = object.center;
				inst.radius = object.radius;
				inst.vb_ao = object.vb_ao_srv;
				inst.vb_wetmap = device->GetDescriptorIndex(&object.wetmap, SubresourceType::SRV);
				inst.alphaTest_size = wi::math::pack_half2(XMFLOAT2(1 - object.alphaRef, size));
				inst.SetUserStencilRef(object.userStencilRef);
				inst.rimHighlight = wi::math::pack_half4(XMFLOAT4(object.rimHighlightColor.x * object.rimHighlightColor.w, object.rimHighlightColor.y * object.rimHighlightColor.w, object.rimHighlightColor.z * object.rimHighlightColor.w, object.rimHighlightFalloff));

				std::memcpy(instanceArrayMapped + args.jobIndex, &inst, sizeof(inst)); // memcpy whole structure into mapped pointer to avoid read from uncached memory

				if (TLAS_instancesMapped != nullptr)
				{
					// TLAS instance data:
					RaytracingAccelerationStructureDesc::TopLevel::Instance instance;
					for (int i = 0; i < arraysize(instance.transform); ++i)
					{
						for (int j = 0; j < arraysize(instance.transform[i]); ++j)
						{
							instance.transform[i][j] = worldMatrix.m[j][i];
						}
					}
					instance.instance_id = args.jobIndex;
					instance.instance_mask = layerMask == 0 ? 0 : 0xFF;
					if (!object.IsRenderable() || !mesh.IsRenderable())
					{
						instance.instance_mask = 0;
					}
					if (!object.IsCastingShadow())
					{
						instance.instance_mask &= ~wi::renderer::raytracing_inclusion_mask_shadow;
					}
					if (object.IsNotVisibleInReflections())
					{
						instance.instance_mask &= ~wi::renderer::raytracing_inclusion_mask_reflection;
					}
					if (object.GetFilterMask() & FILTER_WATER)
					{
						instance.instance_mask &= ~wi::renderer::raytracing_inclusion_mask_shadow;
					}
					instance.bottom_level = &mesh.BLASes[object.lod];
					instance.instance_contribution_to_hit_group_index = 0;
					instance.flags = 0;

					if (mesh.IsDoubleSided() || mesh._flags & MeshComponent::TLAS_FORCE_DOUBLE_SIDED)
					{
						instance.flags |= RaytracingAccelerationStructureDesc::TopLevel::Instance::FLAG_TRIANGLE_CULL_DISABLE;
					}

					if (XMVectorGetX(XMMatrixDeterminant(W)) > 0)
					{
						// There is a mismatch between object space winding and BLAS winding:
						//	https://docs.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_raytracing_instance_flags
						instance.flags |= RaytracingAccelerationStructureDesc::TopLevel::Instance::FLAG_TRIANGLE_FRONT_COUNTERCLOCKWISE;
					}

					void* dest = (void*)((size_t)TLAS_instancesMapped + (size_t)args.jobIndex * device->GetTopLevelAccelerationStructureInstanceSize());
					device->WriteTopLevelAccelerationStructureInstance(&instance, dest);
				}

				// lightmap things:
				if (object.IsLightmapRenderRequested() && dt > 0)
				{
					if (!object.lightmap_render.IsValid())
					{
						object.lightmapWidth = wi::math::GetNextPowerOfTwo(object.lightmapWidth + 1) / 2;
						object.lightmapHeight = wi::math::GetNextPowerOfTwo(object.lightmapHeight + 1) / 2;

						// align to BC6 block size:
						object.lightmapWidth = wi::graphics::AlignTo(object.lightmapWidth, 4u);
						object.lightmapHeight = wi::graphics::AlignTo(object.lightmapHeight, 4u);

						object.lightmapWidth = clamp(object.lightmapWidth, 16u, 16384u);
						object.lightmapHeight = clamp(object.lightmapHeight, 16u, 16384u);

						TextureDesc desc;
						desc.width = object.lightmapWidth;
						desc.height = object.lightmapHeight;
						desc.bind_flags = BindFlag::RENDER_TARGET | BindFlag::SHADER_RESOURCE;
						// Note: we need the full precision format to achieve correct accumulative blending! 
						//	But the final lightmap will be compressed into an optimal format when the rendering is finished
						desc.format = Format::R32G32B32A32_FLOAT;

						device->CreateTexture(&desc, nullptr, &object.lightmap_render);
						device->SetName(&object.lightmap_render, "lightmap_render");

						object.lightmapIterationCount = 0; // reset accumulation
					}
					if (!object.lightmap.IsValid())
					{
						TextureDesc desc;
						desc.width = object.lightmapWidth;
						desc.height = object.lightmapHeight;
						desc.bind_flags = BindFlag::UNORDERED_ACCESS | BindFlag::SHADER_RESOURCE;
						desc.format = Format::R16G16B16A16_FLOAT; // denoiser needs at least half precision float

						device->CreateTexture(&desc, nullptr, &object.lightmap);
						device->SetName(&object.lightmap, "lightmap");
					}
				}

				if (!object.lightmapTextureData.empty() && !object.lightmap.IsValid())
				{
					// Create a GPU-side per object lightmap if there is none yet, but the data exists already:
					const size_t lightmap_size = object.lightmapTextureData.size();
					if (lightmap_size == object.lightmapWidth * object.lightmapHeight * sizeof(XMFLOAT4))
					{
						object.lightmap.desc.format = Format::R32G32B32A32_FLOAT;
					}
					else if (lightmap_size == object.lightmapWidth * object.lightmapHeight * sizeof(XMHALF4))
					{
						object.lightmap.desc.format = Format::R16G16B16A16_FLOAT;
					}
					else if (lightmap_size == object.lightmapWidth * object.lightmapHeight * sizeof(PackedVector::XMFLOAT3PK))
					{
						object.lightmap.desc.format = Format::R11G11B10_FLOAT;
					}
					else if (lightmap_size == (object.lightmapWidth / GetFormatBlockSize(Format::BC6H_UF16)) * (object.lightmapHeight / GetFormatBlockSize(Format::BC6H_UF16)) * GetFormatStride(Format::BC6H_UF16))
					{
						object.lightmap.desc.format = Format::BC6H_UF16;
					}
					else
					{
						wi::backlog::post("Invalid or old lightmap data found, it will be discarded. Re-render the lightmap if required.", wi::backlog::LogLevel::Warning);
						object.lightmapTextureData.clear();
					}
					if (object.lightmap.desc.format != Format::UNKNOWN)
					{
						wi::texturehelper::CreateTexture(object.lightmap, object.lightmapTextureData.data(), object.lightmapWidth, object.lightmapHeight, object.lightmap.desc.format);
						device->SetName(&object.lightmap, "lightmap");
					}
				}

				aabb.layerMask = layerMask;

				// GGMAX DIAG (temporary, 2026-07-25 corruption hunt): corrupt-geometry tripwire.
				// If an object's world AABB goes absurd (NaN / island-scale radius / stratospheric
				// center), log WHO it is to corrupt_geometry.txt next to the exe. Discriminates:
				// world AABB insane + mesh AABB sane => matrix garbage; mesh AABB insane =>
				// vertex garbage baked at creation. Silent while giant corruption is ON SCREEN
				// => the garbage is GPU-side (buffer/binding), not CPU transforms. Capped + rare;
				// remove when the hunt closes.
				{
					const XMFLOAT3 gg_c = aabb.getCenter();
					const float gg_r = aabb.getRadius();
					const float gg_mesh_r = mesh.aabb.getRadius();
					const bool gg_nan = !std::isfinite(gg_r) || !std::isfinite(gg_c.x) || !std::isfinite(gg_c.y) || !std::isfinite(gg_c.z) || !std::isfinite(gg_mesh_r);
					// Matrix-garbage detector: world AABB absurd while the MESH itself is sane.
					// Meshes that are giant BY DESIGN (editor "box" helper, radius 3.5M — it
					// exhausted the first tripwire's cap with false positives) are excluded.
					const bool gg_matrix_garbage = std::isfinite(gg_mesh_r) && gg_mesh_r < 300000.0f &&
						(gg_r > 400000.0f || gg_c.y > 250000.0f || gg_c.y < -250000.0f);
					// GGMAX 12-20 (Lee: "skip parked objects in the engine check"): GameGuru hides objects by PARKING them
					// far outside the world - the AI debug-ray visual and the EBE tool objects at -999999 on every axis,
					// hidden Behavior markers at (0,-999999,0), hidden group masters at y -500000, Character Creator
					// previews at 500000 on every axis, and collected pickups at their world position -999999 on every
					// axis. That is not corruption, but every Test Level with characters wrote corrupt_geometry.txt next
					// to the exe (a public alpha install got one on the first Test Level).
					// Parked = the object's OWN box (mesh AABB x world matrix, before the armature merge above - a
					// collected clone shares its master's armature, parked at +100000, which stretches the merged box
					// to r ~962k) is small (r < the 300000 "giant by design" limit), lies WHOLLY beyond 250000 on some
					// axis, and within 2,000,000 (an absurd translation is still reported) - so any small object far out
					// is skipped, not only a park. Computed only for an object that already looks like garbage.
					// Replay of the build area's 1500 recorded hits: 1462 skipped (4 of them small unnamed far objects, not
					// parks); still reported: 2 NaN, and a planet ring scaled 600x/640x near the world (36, user content).
					bool gg_parked = false;
					if (!gg_nan && gg_matrix_garbage)
					{
						const AABB gg_own = mesh.aabb.transform(transform.world);
						const XMFLOAT3 gg_oc = gg_own.getCenter();
						const float gg_or = gg_own.getRadius();
						const float gg_far = std::max(fabsf(gg_oc.x), std::max(fabsf(gg_oc.y), fabsf(gg_oc.z)));
						gg_parked = std::isfinite(gg_or) && std::isfinite(gg_far) && gg_or < 300000.0f &&
							(gg_far - gg_or) > 250000.0f && gg_far < 2000000.0f;
					}
					if (gg_nan || (gg_matrix_garbage && !gg_parked))
					{
						static std::atomic<uint32_t> gg_trip_count{ 0 };
						const uint32_t gg_n = gg_trip_count.fetch_add(1);
						if (gg_n < 4096)
						{
							static std::mutex gg_trip_mutex;
							std::scoped_lock gg_lck(gg_trip_mutex);
							// one log per entity per process — spam from a single bad entity
							// must never mask other writers
							static wi::unordered_set<Entity> gg_seen;
							FILE* gg_f = (gg_seen.count(entity) == 0 && gg_seen.size() <= 256) ? fopen(wi::helper::GetDiagnosticPath("corrupt_geometry.txt").c_str(), "a") : nullptr;
							if (gg_f != nullptr)
							{
								gg_seen.insert(entity);
								const NameComponent* gg_nm = names.GetComponent(entity);
								const NameComponent* gg_mnm = names.GetComponent(object.meshID);
								fprintf(gg_f, "[hit %u] entity=%llu name=\"%s\" mesh=%llu meshname=\"%s\" worldAABB c=(%.1f,%.1f,%.1f) r=%.1f meshAABB r=%.1f\n",
									gg_n, (unsigned long long)entity, gg_nm ? gg_nm->name.c_str() : "?",
									(unsigned long long)object.meshID, gg_mnm ? gg_mnm->name.c_str() : "?",
									gg_c.x, gg_c.y, gg_c.z, gg_r, mesh.aabb.getRadius());
								const XMFLOAT4X4& gg_w = transform.world;
								fprintf(gg_f, "  W=[%.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.1f %.1f %.1f %.4f]\n",
									gg_w._11, gg_w._12, gg_w._13, gg_w._14, gg_w._21, gg_w._22, gg_w._23, gg_w._24,
									gg_w._31, gg_w._32, gg_w._33, gg_w._34, gg_w._41, gg_w._42, gg_w._43, gg_w._44);
								fclose(gg_f);
							}
						}
					}
				}

				// parallel bounds computation using shared memory:
				AABB& shared_bounds = parallel_bounds[args.groupID];
				if (args.isFirstJobInGroup)
				{
					shared_bounds = aabb_objects[args.jobIndex];
				}
				else
				{
					shared_bounds = AABB::Merge(shared_bounds, aabb_objects[args.jobIndex]);
				}
			}

		});
	}
	void Scene::RunCameraUpdateSystem(wi::jobsystem::context& ctx)
	{
		wi::jobsystem::Dispatch(ctx, (uint32_t)cameras.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			CameraComponent& camera = cameras[args.jobIndex];
			Entity entity = cameras.GetEntity(args.jobIndex);
			const TransformComponent* transform = transforms.GetComponent(entity);
			if (transform != nullptr)
			{
				camera.TransformCamera(*transform);
			}
			camera.UpdateCamera();
		});
	}
	void Scene::RunDecalUpdateSystem(wi::jobsystem::context& ctx)
	{
		aabb_decals.resize(decals.GetCount());

		for (size_t i = 0; i < decals.GetCount(); ++i)
		{
			DecalComponent& decal = decals[i];
			Entity entity = decals.GetEntity(i);
			if (!transforms.Contains(entity))
				continue;
			const TransformComponent& transform = *transforms.GetComponent(entity);
			decal.world = transform.world;

			XMMATRIX W = XMLoadFloat4x4(&decal.world);
			XMVECTOR front = XMVectorSet(0, 0, -1, 0);
			front = XMVector3TransformNormal(front, W);
			front = XMVector3Normalize(front);
			XMStoreFloat3(&decal.front, front);

			XMVECTOR S, R, T;
			XMMatrixDecompose(&S, &R, &T, W);
			XMStoreFloat3(&decal.position, T);
			XMFLOAT3 scale;
			XMStoreFloat3(&scale, S);
			decal.range = std::max(scale.x, std::max(scale.y, scale.z)) * 2;

			AABB& aabb = aabb_decals[i];
			aabb.createFromHalfWidth(XMFLOAT3(0, 0, 0), XMFLOAT3(1, 1, 1));
			aabb = aabb.transform(transform.world);

			const LayerComponent* layer = layers.GetComponent(entity);
			if (layer == nullptr)
			{
				aabb.layerMask = ~0;
			}
			else
			{
				aabb.layerMask = layer->GetLayerMask();
			}

			const MaterialComponent& material = *materials.GetComponent(entity);
			decal.color = material.baseColor;
			decal.emissive = material.GetEmissiveStrength();
			decal.texture = material.textures[MaterialComponent::BASECOLORMAP].resource;
			decal.normal = material.textures[MaterialComponent::NORMALMAP].resource;
			decal.surfacemap = material.textures[MaterialComponent::SURFACEMAP].resource;
			decal.displacementmap = material.textures[MaterialComponent::DISPLACEMENTMAP].resource;
			decal.normal_strength = material.normalMapStrength;
			decal.displacement_strength = material.parallaxOcclusionMapping;
			decal.texMulAdd = material.texMulAdd;
		}
	}
	void Scene::RunProbeUpdateSystem(wi::jobsystem::context& ctx)
	{
		aabb_probes.resize(probes.GetCount());

		if (dt == 0)
			return;

		for (size_t probeIndex = 0; probeIndex < probes.GetCount(); ++probeIndex)
		{
			EnvironmentProbeComponent& probe = probes[probeIndex];
			Entity entity = probes.GetEntity(probeIndex);
			if (!transforms.Contains(entity))
				continue;
			const TransformComponent& transform = *transforms.GetComponent(entity);

			probe.position = transform.GetPosition();

			XMMATRIX W = XMLoadFloat4x4(&transform.world);
			XMStoreFloat4x4(&probe.inverseMatrix, XMMatrixInverse(nullptr, W));

			XMVECTOR S, R, T;
			XMMatrixDecompose(&S, &R, &T, W);
			XMFLOAT3 scale;
			XMStoreFloat3(&scale, S);
			probe.range = std::max(scale.x, std::max(scale.y, scale.z)) * 2;

			AABB& aabb = aabb_probes[probeIndex];
			aabb.createFromHalfWidth(XMFLOAT3(0, 0, 0), XMFLOAT3(1, 1, 1));
			aabb = aabb.transform(transform.world);

			const LayerComponent* layer = layers.GetComponent(entity);
			if (layer == nullptr)
			{
				aabb.layerMask = ~0;
			}
			else
			{
				aabb.layerMask = layer->GetLayerMask();
			}

			if (probe.IsDirty() || probe.IsRealTime())
			{
				probe.SetDirty(false);
				probe.render_dirty = true;
			}

			probe.CreateRenderData();
		}

		if (probes.GetCount() == 0)
		{
			global_dynamic_probe.SetRealTime(true);
			global_dynamic_probe.resolution = 64;
			global_dynamic_probe.CreateRenderData();
		}
	}
	void Scene::RunForceUpdateSystem(wi::jobsystem::context& ctx)
	{
		wi::jobsystem::Dispatch(ctx, (uint32_t)forces.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			ForceFieldComponent& force = forces[args.jobIndex];
			Entity entity = forces.GetEntity(args.jobIndex);
			if (!transforms.Contains(entity))
				return;
			const TransformComponent& transform = *transforms.GetComponent(entity);

			XMMATRIX W = XMLoadFloat4x4(&transform.world);
			XMVECTOR S, R, T;
			XMMatrixDecompose(&S, &R, &T, W);

			XMStoreFloat3(&force.position, T);
			XMStoreFloat3(&force.direction, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(0, -1, 0, 0), W)));

		});
	}
	void Scene::RunLightUpdateSystem(wi::jobsystem::context& ctx)
	{
		aabb_lights.resize(lights.GetCount());

		wi::jobsystem::Dispatch(ctx, (uint32_t)lights.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			LightComponent& light = lights[args.jobIndex];
			Entity entity = lights.GetEntity(args.jobIndex);
			if (!transforms.Contains(entity))
				return;
			const TransformComponent& transform = *transforms.GetComponent(entity);
			AABB& aabb = aabb_lights[args.jobIndex];

			light.occlusionquery = -1;

			const LayerComponent* layer = layers.GetComponent(entity);
			if (layer == nullptr)
			{
				aabb.layerMask = ~0;
			}
			else
			{
				aabb.layerMask = layer->GetLayerMask();
			}

			XMMATRIX W = XMLoadFloat4x4(&transform.world);
			XMVECTOR S, R, T;
			XMMatrixDecompose(&S, &R, &T, W);

			XMStoreFloat3(&light.position, T);
			XMStoreFloat4(&light.rotation, R);
			XMStoreFloat3(&light.scale, S);
			XMStoreFloat3(&light.direction, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(0, 1, 0, 0), W)));

			switch (light.type)
			{
			default:
			case LightComponent::DIRECTIONAL:
				XMStoreFloat3(&light.direction, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(0, 1, 0, 0), W)));
				aabb.createFromHalfWidth(XMFLOAT3(0, 0, 0), XMFLOAT3(FLT_MAX, FLT_MAX, FLT_MAX));
				locker.lock();
				if (args.jobIndex < weather.most_important_light_index)
				{
					weather.most_important_light_index = args.jobIndex;
					weather.sunColor = light.color;
					weather.gg_sun_colour_peak = std::max(light.color.x, std::max(light.color.y, light.color.z)); // GGMAX 3.181
					weather.sunColor.x *= light.intensity;
					weather.sunColor.y *= light.intensity;
					weather.sunColor.z *= light.intensity;
					weather.sunDirection = light.direction;
					weather.stars_rotation_quaternion = light.rotation;
				}
				locker.unlock();
				break;
			case LightComponent::SPOT:
				XMStoreFloat3(&light.direction, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(0, 1, 0, 0), W)));
				aabb.createFromHalfWidth(light.position, XMFLOAT3(light.GetRange(), light.GetRange(), light.GetRange()));
				break;
			case LightComponent::POINT:
				XMStoreFloat3(&light.direction, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(1, 0, 0, 0), W)));
				aabb.createFromHalfWidth(light.position, XMFLOAT3(light.GetRange(), light.GetRange(), light.GetRange()));
				break;
			case LightComponent::RECTANGLE:
				XMStoreFloat3(&light.direction, XMVector3Normalize(XMVector3TransformNormal(XMVectorSet(0, 0, -1, 0), W)));
				aabb.createFromHalfWidth(light.position, XMFLOAT3(light.GetRange(), light.GetRange(), light.GetRange()));
				break;
			}

			light.maskTexDescriptor = -1;

			GraphicsDevice* device = GetDevice();

			if (light.type == LightComponent::SPOT || light.type == LightComponent::POINT || light.type == LightComponent::RECTANGLE)
			{
				// Material can be used as mask texture for spot, rectangle and point lights:
				const MaterialComponent* material = materials.GetComponent(entity);
				if (material != nullptr && material->textures[MaterialComponent::BASECOLORMAP].resource.IsValid())
				{
					const Texture& tex = material->textures[MaterialComponent::BASECOLORMAP].resource.GetTexture();
					if (
						(light.type == LightComponent::RECTANGLE && !has_flag(tex.desc.misc_flags, ResourceMiscFlag::TEXTURECUBE)) ||
						(light.type == LightComponent::SPOT && !has_flag(tex.desc.misc_flags, ResourceMiscFlag::TEXTURECUBE)) ||
						(light.type == LightComponent::POINT && has_flag(tex.desc.misc_flags, ResourceMiscFlag::TEXTURECUBE))
						)
					{
						light.maskTexDescriptor = device->GetDescriptorIndex(&tex, SubresourceType::SRV, material->textures[MaterialComponent::BASECOLORMAP].resource.GetTextureSRGBSubresource());
					}
				}
			}

			if (light.type == LightComponent::SPOT || light.type == LightComponent::RECTANGLE)
			{
				// Video attachment will overwrite texture mask for spotlight and rectangle light:
				const VideoComponent* video = videos.GetComponent(entity);
				if (video != nullptr)
				{
					Texture videoTexture = video->videoinstance.GetCurrentFrameTexture();
					light.maskTexDescriptor = device->GetDescriptorIndex(&videoTexture, SubresourceType::SRV, video->videoinstance.GetCurrentFrameTextureSRGBSubresource());
				}
			}

			if (light.cameraSource != INVALID_ENTITY)
			{
				const CameraComponent* camera = cameras.GetComponent(light.cameraSource);
				if (camera != nullptr && camera->render_to_texture.rendertarget_render.IsValid())
				{
					// Camera attachment will overwrite texture slots on shader side:
					int descriptor = GetDevice()->GetDescriptorIndex(&camera->render_to_texture.rendertarget_render, SubresourceType::SRV);
					light.maskTexDescriptor = descriptor;
				}
			}

		});
	}
	void Scene::RunParticleUpdateSystem(wi::jobsystem::context& ctx)
	{
		wi::jobsystem::Dispatch(ctx, (uint32_t)hairs.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			HairParticleSystem& hair = hairs[args.jobIndex];
			Entity entity = hairs.GetEntity(args.jobIndex);
			if (!transforms.Contains(entity))
				return;

			if (hair.IsDirty())
			{
				hair.SetDirty(false);
			}

			const LayerComponent* layer = layers.GetComponent(entity);
			if (layer != nullptr)
			{
				hair.layerMask = layer->GetLayerMask();
			}

			if (hair.meshID != INVALID_ENTITY)
			{
				const MeshComponent* mesh = meshes.GetComponent(hair.meshID);

				if (mesh != nullptr)
				{
					const TransformComponent& transform = *transforms.GetComponent(entity);

					hair.UpdateCPU(transform, *mesh, dt);
				}
			}

			GraphicsDevice* device = wi::graphics::GetDevice();

			uint32_t indexCount = hair.GetIndexCount();
			uint32_t triangleCount = indexCount / 3u;
			uint32_t meshletCount = triangle_count_to_meshlet_count(triangleCount);
			uint32_t meshletOffset = meshletAllocator.fetch_add(meshletCount, std::memory_order_relaxed);

			ShaderGeometry geometry = shader_geometry_null;
			geometry.indexOffset = 0;
			geometry.indexCount = indexCount;
			geometry.materialIndex = (uint)materials.GetIndex(entity);
			geometry.ib = hair.prim_view.descriptor_srv;
			geometry.vb_pos_wind = hair.vb_pos[0].descriptor_srv;
			geometry.vb_nor = hair.vb_nor.descriptor_srv;
			geometry.vb_pre = hair.vb_pos[1].descriptor_srv;
			geometry.vb_uvs = hair.vb_uvs.descriptor_srv;
			geometry.flags = SHADERMESH_FLAG_DOUBLE_SIDED | SHADERMESH_FLAG_HAIRPARTICLE;
			geometry.meshletOffset = 0;
			geometry.meshletCount = meshletCount;
			geometry.aabb_min = hair.aabb._min;
			geometry.aabb_max = hair.aabb._max;

			size_t geometryAllocation = geometryAllocator.fetch_add(1);
			std::memcpy(geometryArrayMapped + geometryAllocation, &geometry, sizeof(geometry));
			hair.gg_geometry_index = (uint32_t)geometryAllocation; // GGMAX 1.37d: for the frozen-velocity patch

			ShaderMeshInstance inst;
			inst.init();
			inst.uid = entity;
			inst.layerMask = hair.layerMask;
			inst.emissive = wi::math::pack_half3(XMFLOAT3(1, 1, 1));
			inst.color = wi::math::pack_half4(XMFLOAT4(1, 1, 1, 1));
			inst.center = hair.aabb.getCenter();
			inst.radius = hair.aabb.getRadius();
			inst.geometryOffset = (uint)geometryAllocation;
			inst.geometryCount = 1;
			inst.baseGeometryOffset = inst.geometryOffset;
			inst.baseGeometryCount = inst.geometryCount;
			inst.meshletOffset = meshletOffset;
			inst.vb_wetmap = hair.wetmap.descriptor_srv;

			XMFLOAT4X4 remapMatrix = wi::math::IDENTITY_MATRIX;
			if (IsFormatUnorm(hair.position_format))
			{
				XMStoreFloat4x4(&remapMatrix, hair.aabb.getUnormRemapMatrix());
				inst.transform.Create(remapMatrix);
			}
			else
			{
				inst.transform.init();
			}
			inst.transformPrev = inst.transform;

			const size_t instanceIndex = objects.GetCount() + args.jobIndex;
			std::memcpy(instanceArrayMapped + instanceIndex, &inst, sizeof(inst));

			if (TLAS_instancesMapped != nullptr)
			{
				if (!hair.BLAS.IsValid())
				{
					hair.CreateRaytracingRenderData();
				}
				if (hair.BLAS.IsValid())
				{
					// TLAS instance data:
					RaytracingAccelerationStructureDesc::TopLevel::Instance instance;
					for (int i = 0; i < arraysize(instance.transform); ++i)
					{
						for (int j = 0; j < arraysize(instance.transform[i]); ++j)
						{
							instance.transform[i][j] = remapMatrix.m[j][i];
						}
					}
					instance.instance_id = (uint32_t)instanceIndex;
					instance.instance_mask = hair.layerMask == 0 ? 0 : 0xFF;
					const MaterialComponent* material = materials.GetComponent(entity);
					if (material != nullptr && !material->IsCastingShadow())
					{
						instance.instance_mask &= ~wi::renderer::raytracing_inclusion_mask_shadow;
					}
					instance.bottom_level = &hair.BLAS;
					instance.instance_contribution_to_hit_group_index = 0;
					instance.flags = RaytracingAccelerationStructureDesc::TopLevel::Instance::FLAG_TRIANGLE_CULL_DISABLE;

					void* dest = (void*)((size_t)TLAS_instancesMapped + instanceIndex * device->GetTopLevelAccelerationStructureInstanceSize());
					device->WriteTopLevelAccelerationStructureInstance(&instance, dest);
				}
			}

		});

		wi::jobsystem::Dispatch(ctx, (uint32_t)emitters.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {

			EmittedParticleSystem& emitter = emitters[args.jobIndex];
			Entity entity = emitters.GetEntity(args.jobIndex);
			if (!transforms.Contains(entity))
				return;

			MaterialComponent* material = materials.GetComponent(entity);
			if (material != nullptr)
			{
				if (!material->IsUsingVertexColors())
				{
					material->SetUseVertexColors(true);
				}
				if (emitter.shaderType == EmittedParticleSystem::PARTICLESHADERTYPE::SOFT_LIGHTING)
				{
					material->shaderType = MaterialComponent::SHADERTYPE_PBR;
				}
				else
				{
					material->shaderType = MaterialComponent::SHADERTYPE_UNLIT;
				}
			}

			const LayerComponent* layer = layers.GetComponent(entity);
			if (layer != nullptr)
			{
				emitter.layerMask = layer->GetLayerMask();
			}

			const TransformComponent& transform = *transforms.GetComponent(entity);
			emitter.UpdateCPU(transform, dt);
			if (emitter.IsInactive()) // check after UpdateCPU
				return; // can skip writing TLAS instace below

			GraphicsDevice* device = wi::graphics::GetDevice();

			ShaderGeometry geometry = shader_geometry_null;
			geometry.indexOffset = 0;
			geometry.indexCount = emitter.GetMaxParticleCount() * 6;
			geometry.materialIndex = (uint)materials.GetIndex(entity);
			geometry.ib = device->GetDescriptorIndex(&emitter.primitiveBuffer, SubresourceType::SRV);
			geometry.vb_pos_wind = emitter.vb_pos.descriptor_srv;
			geometry.vb_nor = emitter.vb_nor.descriptor_srv;
			geometry.vb_uvs = emitter.vb_uvs.descriptor_srv;
			geometry.vb_col = emitter.vb_col.descriptor_srv;
			geometry.flags = SHADERMESH_FLAG_DOUBLE_SIDED | SHADERMESH_FLAG_EMITTEDPARTICLE;

			size_t geometryAllocation = geometryAllocator.fetch_add(1);
			std::memcpy(geometryArrayMapped + geometryAllocation, &geometry, sizeof(geometry));

			ShaderMeshInstance inst;
			inst.init();
			inst.uid = entity;
			inst.layerMask = emitter.layerMask;
			inst.emissive = wi::math::pack_half3(XMFLOAT3(1, 1, 1));
			inst.color = wi::math::pack_half4(XMFLOAT4(1, 1, 1, 1));
			inst.geometryOffset = (uint)geometryAllocation;
			inst.geometryCount = 1;
			inst.baseGeometryOffset = inst.geometryOffset;
			inst.baseGeometryCount = inst.geometryCount;

			const size_t instanceIndex = objects.GetCount() + hairs.GetCount() + args.jobIndex;
			std::memcpy(instanceArrayMapped + instanceIndex, &inst, sizeof(inst));

			if (TLAS_instancesMapped != nullptr)
			{
				if (!emitter.BLAS.IsValid())
				{
					emitter.CreateRaytracingRenderData();
				}

				// TLAS instance data:
				RaytracingAccelerationStructureDesc::TopLevel::Instance instance;
				for (int i = 0; i < arraysize(instance.transform); ++i)
				{
					for (int j = 0; j < arraysize(instance.transform[i]); ++j)
					{
						instance.transform[i][j] = wi::math::IDENTITY_MATRIX.m[j][i];
					}
				}
				instance.instance_id = (uint32_t)instanceIndex;
				instance.instance_mask = emitter.layerMask == 0 ? 0 : 0xFF;
				if (material != nullptr && !material->IsCastingShadow())
				{
					instance.instance_mask &= ~wi::renderer::raytracing_inclusion_mask_shadow;
				}
				instance.bottom_level = &emitter.BLAS;
				instance.instance_contribution_to_hit_group_index = 0;
				instance.flags = RaytracingAccelerationStructureDesc::TopLevel::Instance::FLAG_TRIANGLE_CULL_DISABLE;

				void* dest = (void*)((size_t)TLAS_instancesMapped + instanceIndex * device->GetTopLevelAccelerationStructureInstanceSize());
				device->WriteTopLevelAccelerationStructureInstance(&instance, dest);
			}

		});
	}
	void Scene::RunWeatherUpdateSystem(wi::jobsystem::context& ctx)
	{
		if (weathers.GetCount() > 0)
		{
			// GGMAX (Lee 2026-11-05): tree sway state, advanced on the COMPONENT (the copy below is remade every frame):
			// - the sway phase advances by Wind Speed x dt, wrapped at 20 pi (the shader uses it x1, x0.8, x1.2, x1.5 -
			//   all whole turns at 20 pi), so a Wind Speed change alters only the rate;
			// - the gust pattern is carried downwind by the gust travel speed x dt in WORLD units (the pattern itself lies
			//   in fixed map axes), so turning the wind only steers where it drifts;
			// - independence, randomness and the gust length EASE toward GameGuru's values (~0.7 s), so clicking a slider
			//   never makes every tree jump;
			// - a non-finite value (a typed-in 1e39) is treated as 0 instead of poisoning the state for the session.
			{
				WeatherComponent& wc = weathers[0];
				auto finite = [](float v) { return std::isfinite(v) ? v : 0.0f; };
				const float twoPi = 6.28318530718f;
				const float step = (std::isfinite(dt) && dt > 0) ? std::min(dt, 0.25f) : 0.0f;   // a long load is not a gust
				const float speed = std::max(0.0f, finite(wc.windSpeed));
				wc.gg_objectSwayPhase = std::fmod(finite(wc.gg_objectSwayPhase) + speed * step, twoPi * 10.0f);
				const float travel = speed * GG_WIND_GUST_TRAVEL_PER_SPEED;
				const float wdx = finite(wc.windDirection.x), wdz = finite(wc.windDirection.z);
				const float wl = std::sqrt(wdx * wdx + wdz * wdz);
				wc.gg_objectGustOffsetX = finite(wc.gg_objectGustOffsetX);
				wc.gg_objectGustOffsetZ = finite(wc.gg_objectGustOffsetZ);
				if (wl > 1e-6f)
				{
					wc.gg_objectGustOffsetX += wdx / wl * travel * step;
					wc.gg_objectGustOffsetZ += wdz / wl * travel * step;
				}
				if (std::fabs(wc.gg_objectGustOffsetX) > 4.0e7f || std::fabs(wc.gg_objectGustOffsetZ) > 4.0e7f)
				{
					wc.gg_objectGustOffsetX = 0.0f;   // ~11 h at the fastest wind: start over before float precision shows
					wc.gg_objectGustOffsetZ = 0.0f;
				}
				const float targetRcp = finite(wc.gg_objectWindSpaceRcp) > 0 ? finite(wc.gg_objectWindSpaceRcp) : 1.0f;
				const float targetK = std::max(0.0f, std::min(1.0f, finite(wc.gg_objectWindIndependence)));
				const float targetR = std::max(0.0f, finite(wc.windRandomness));
				if (!(finite(wc.gg_objectEasedSpaceRcp) > 0))
				{
					wc.gg_objectEasedSpaceRcp = targetRcp;
					wc.gg_objectEasedIndependence = targetK;
					wc.gg_objectEasedRandomness = targetR;
				}
				else
				{
					const float ease = 1.0f - std::exp(-step / 0.7f);
					wc.gg_objectEasedSpaceRcp += (targetRcp - wc.gg_objectEasedSpaceRcp) * ease;
					wc.gg_objectEasedIndependence = finite(wc.gg_objectEasedIndependence) + (targetK - finite(wc.gg_objectEasedIndependence)) * ease;
					wc.gg_objectEasedRandomness = finite(wc.gg_objectEasedRandomness) + (targetR - finite(wc.gg_objectEasedRandomness)) * ease;
				}
			}
			weather = weathers[0];
			weather.most_important_light_index = ~0;

			if (weather.IsOceanEnabled() && !ocean.IsValid())
			{
				OceanRegenerate();
			}
			if (!weather.IsOceanEnabled())
			{
				ocean = {};
			}

			// Ocean occlusion status:
			if (!wi::renderer::GetFreezeCullingCameraEnabled() && weather.IsOceanEnabled())
			{
				ocean.occlusionHistory <<= 1u; // advance history by 1 frame
				int query_id = ocean.occlusionQueries[queryheap_idx];
				if (queryResultBuffer[queryheap_idx].mapped_data != nullptr && query_id >= 0)
				{
					uint64_t visible = ((uint64_t*)queryResultBuffer[queryheap_idx].mapped_data)[query_id];
					if (visible)
					{
						ocean.occlusionHistory |= 1; // visible
					}
				}
				else
				{
					ocean.occlusionHistory |= 1; // visible
				}
			}
			ocean.occlusionQueries[queryheap_idx] = -1; // invalidate query
		}

		if (ocean.IsValid())
		{
			ocean.params = weather.oceanParameters;
		}

		if (weather.rain_amount > 0)
		{
			GraphicsDevice* device = wi::graphics::GetDevice();
			rainEmitter.opacityCurveControlPeakStart = 0;
			rainEmitter._flags |= wi::EmittedParticleSystem::FLAG_USE_RAIN_BLOCKER;
			rainEmitter.shaderType = wi::EmittedParticleSystem::PARTICLESHADERTYPE::SOFT_LIGHTING;
			rainEmitter.SetCollidersDisabled(true);
			rainEmitter.SetVolumeEnabled(true);
			constexpr uint32_t target_max_particle_count = 1000000;
			if (rainEmitter.GetMaxParticleCount() != target_max_particle_count)
			{
				rainEmitter.SetMaxParticleCount(target_max_particle_count);
			}
			rainEmitter.count = wi::math::Lerp(0, (float)target_max_particle_count, weather.rain_amount);
			rainEmitter.life = 1;
			rainEmitter.size = weather.rain_scale;
			rainEmitter.random_factor = weather.windRandomness;
			rainEmitter.random_life = 1;
			rainEmitter.motionBlurAmount = weather.rain_length;
			rainEmitter.velocity = XMFLOAT3(
				weather.windDirection.x * weather.windSpeed,
				-weather.rain_speed,
				weather.windDirection.z * weather.windSpeed
			);
			rainMaterial.SetUseVertexColors(true);
			rainMaterial.shaderType = MaterialComponent::SHADERTYPE_PBR;
			rainMaterial.subsurfaceScattering = XMFLOAT4(1, 1, 1, 2);
			rainMaterial.userBlendMode = BLENDMODE_ALPHA;
			rainMaterial.baseColor = weather.rain_color;
			if (!rainMaterial.textures[MaterialComponent::BASECOLORMAP].resource.IsValid())
			{
				Texture gradientTex = wi::texturehelper::CreateGradientTexture(
					wi::texturehelper::GradientType::Circular,
					64, 64,
					XMFLOAT2(0.5f, 0.5f), XMFLOAT2(0.5f, 0),
					wi::texturehelper::GradientFlags::Smoothstep | wi::texturehelper::GradientFlags::Inverse
				);
				Texture gradientTexBC;
				TextureDesc desc = gradientTex.GetDesc();
				desc.format = Format::BC4_UNORM;
				desc.swizzle = { wi::graphics::ComponentSwizzle::ONE,wi::graphics::ComponentSwizzle::ONE,wi::graphics::ComponentSwizzle::ONE,wi::graphics::ComponentSwizzle::R };
				bool success = device->CreateTexture(&desc, nullptr, &gradientTexBC);
				assert(success);
				wi::renderer::AddDeferredBlockCompression(gradientTex, gradientTexBC);
				rainMaterial.textures[MaterialComponent::BASECOLORMAP].resource.SetTexture(gradientTexBC);
			}
			if (!rainMaterial.textures[MaterialComponent::NORMALMAP].resource.IsValid())
			{
				Texture gradientTex = wi::texturehelper::CreateLensDistortionNormalMap(
					32, 32
				);
				Texture gradientTexBC;
				TextureDesc desc = gradientTex.GetDesc();
				desc.format = Format::BC5_UNORM;
				desc.swizzle = { wi::graphics::ComponentSwizzle::R,wi::graphics::ComponentSwizzle::G,wi::graphics::ComponentSwizzle::ONE,wi::graphics::ComponentSwizzle::ONE };
				bool success = device->CreateTexture(&desc, nullptr, &gradientTexBC);
				assert(success);
				wi::renderer::AddDeferredBlockCompression(gradientTex, gradientTexBC);
				rainMaterial.textures[MaterialComponent::NORMALMAP].resource.SetTexture(gradientTexBC);
			}
			//rainMaterial.shadingRate = ShadingRate::RATE_4X4;
			TransformComponent transform;
			transform.scale_local = XMFLOAT3(30, 30, 30);
			transform.translation_local.x = camera.Eye.x + camera.At.x * 10;
			transform.translation_local.y = camera.Eye.y + camera.At.y * 10 + transform.scale_local.y * 0.5f;
			transform.translation_local.z = camera.Eye.z + camera.At.z * 10;
			transform.UpdateTransform();
			rainEmitter.UpdateCPU(transform, dt);
			rain_blocker_dummy_light.cascade_distances[0] = transform.scale_local.x;

			ShaderMaterial material;
			material.init();
			rainMaterial.WriteShaderMaterial(&material);
			std::memcpy(materialArrayMapped + rainMaterialOffset, &material, sizeof(material));

			ShaderGeometry geometry = shader_geometry_null;
			geometry.indexOffset = 0;
			geometry.indexCount = rainEmitter.GetMaxParticleCount() * 6;
			geometry.materialIndex = rainMaterialOffset;
			geometry.ib = device->GetDescriptorIndex(&rainEmitter.primitiveBuffer, SubresourceType::SRV);
			geometry.vb_pos_wind = rainEmitter.vb_pos.descriptor_srv;
			geometry.vb_nor = rainEmitter.vb_nor.descriptor_srv;
			geometry.vb_uvs = rainEmitter.vb_uvs.descriptor_srv;
			geometry.vb_col = rainEmitter.vb_col.descriptor_srv;
			geometry.flags = SHADERMESH_FLAG_DOUBLE_SIDED | SHADERMESH_FLAG_EMITTEDPARTICLE;

			std::memcpy(geometryArrayMapped + rainGeometryOffset, &geometry, sizeof(geometry));

			ShaderMeshInstance inst;
			inst.init();
			inst.uid = 0;
			inst.layerMask = ~0u;
			inst.emissive = wi::math::pack_half3(XMFLOAT3(1, 1, 1));
			inst.color = wi::math::pack_half4(XMFLOAT4(1, 1, 1, 1));
			inst.geometryOffset = (uint)rainGeometryOffset;
			inst.geometryCount = 1;
			inst.baseGeometryOffset = inst.geometryOffset;
			inst.baseGeometryCount = inst.geometryCount;

			const size_t instanceIndex = rainInstanceOffset;
			std::memcpy(instanceArrayMapped + instanceIndex, &inst, sizeof(inst));

			if (TLAS_instancesMapped != nullptr)
			{
				if (!rainEmitter.BLAS.IsValid())
				{
					rainEmitter.CreateRaytracingRenderData();
				}

				// TLAS instance data:
				RaytracingAccelerationStructureDesc::TopLevel::Instance instance;
				for (int i = 0; i < arraysize(instance.transform); ++i)
				{
					for (int j = 0; j < arraysize(instance.transform[i]); ++j)
					{
						instance.transform[i][j] = wi::math::IDENTITY_MATRIX.m[j][i];
					}
				}
				instance.instance_id = (uint32_t)instanceIndex;
				instance.instance_mask = rainEmitter.layerMask == 0 ? 0 : 0xFF;
				instance.bottom_level = &rainEmitter.BLAS;
				instance.instance_contribution_to_hit_group_index = 0;
				instance.flags = RaytracingAccelerationStructureDesc::TopLevel::Instance::FLAG_TRIANGLE_CULL_DISABLE;

				void* dest = (void*)((size_t)TLAS_instancesMapped + instanceIndex * device->GetTopLevelAccelerationStructureInstanceSize());
				device->WriteTopLevelAccelerationStructureInstance(&instance, dest);
			}
		}
		else
		{
			rainMaterial = {};
			rainEmitter = {};
		}

		wetmap_fadeout_time -= dt;
		{
			// GGMAX 3.185: the Wet Surfaces tick box went off - the ground is dry at once, not after 60 seconds of drying
			static bool gg_wets = true;
			if (gg_wets != gg_ocean_wets_surfaces)
			{
				gg_wets = gg_ocean_wets_surfaces;
				if (!gg_wets)
					wetmap_fadeout_time = 0;
			}
		}
		if ((weather.IsOceanEnabled() && gg_ocean_wets_surfaces) || weather.rain_amount > 0)
		{
			wetmap_fadeout_time = 60; // allow 60 sec for remaining wetmaps to fade out
		}
	}
	void Scene::RunSoundUpdateSystem(wi::jobsystem::context& ctx)
	{
		wi::audio::SoundInstance3D instance3D;
		instance3D.listenerPos = camera.Eye;
		instance3D.listenerUp = camera.Up;
		instance3D.listenerFront = camera.At;

		for (size_t i = 0; i < sounds.GetCount(); ++i)
		{
			SoundComponent& sound = sounds[i];

			if (!sound.soundinstance.IsValid() && sound.soundResource.IsValid())
			{
				sound.soundinstance.SetLooped(sound.IsLooped());
				wi::audio::CreateSoundInstance(&sound.soundResource.GetSound(), &sound.soundinstance);
			}

			if (!sound.IsDisable3D())
			{
				Entity entity = sounds.GetEntity(i);
				const TransformComponent* transform = transforms.GetComponent(entity);
				if (transform != nullptr)
				{
					instance3D.emitterPos = transform->GetPosition();
					instance3D.emitterFront = transform->GetForward();
					instance3D.emitterUp = transform->GetUp();
					wi::audio::Update3D(&sound.soundinstance, instance3D);
				}
			}
			if (sound.IsPlaying())
			{
				wi::audio::Play(&sound.soundinstance);
			}
			else
			{
				wi::audio::Stop(&sound.soundinstance);
			}
			wi::audio::SetVolume(sound.volume, &sound.soundinstance);
		}
	}
	void Scene::RunVideoUpdateSystem(wi::jobsystem::context& ctx)
	{
		for (size_t i = 0; i < videos.GetCount(); ++i)
		{
			VideoComponent& video = videos[i];

			if (!video.videoinstance.IsValid() && video.videoResource.IsValid())
			{
				if (wi::video::CreateVideoInstance(&video.videoResource.GetVideo(), &video.videoinstance))
				{
					video.Seek(video.currentTimer);
				}
			}

			video.currentTimer = 0;
			if (video.videoResource.IsValid())
			{
				const wi::video::Video& vid = video.videoResource.GetVideo();
				video.currentTimer = video.videoinstance.current_time;
			}

			if (video.IsPlaying())
			{
				video.videoinstance.flags |= wi::video::VideoInstance::Flags::Playing;
			}
			else
			{
				video.videoinstance.flags &= ~wi::video::VideoInstance::Flags::Playing;
			}

			if (video.IsLooped())
			{
				video.videoinstance.flags |= wi::video::VideoInstance::Flags::Looped;
			}
			else
			{
				video.videoinstance.flags &= ~wi::video::VideoInstance::Flags::Looped;
			}

			video.videoinstance.flags |= wi::video::VideoInstance::Flags::Mipmapped;

			wi::video::UpdateVideo(&video.videoinstance, dt);
		}
	}
	void Scene::RunScriptUpdateSystem(wi::jobsystem::context& ctx)
	{
		if (dt == 0)
			return; // not allowed to be run when dt == 0 as it could be on separate thread!
		auto range = wi::profiler::BeginRangeCPU("Script Components");
		for (size_t i = 0; i < scripts.GetCount(); ++i)
		{
			ScriptComponent& script = scripts[i];
			Entity entity = scripts.GetEntity(i);

			if (script.IsPlaying())
			{
				if (script.resource.IsValid() && (script.script.empty() || script.script_hash != script.resource.GetScriptHash()))
				{
					script.script.clear();
					script.script_hash = script.resource.GetScriptHash();
					std::string str = script.resource.GetScript();
					wi::lua::AttachScriptParameters(str, script.filename, wi::lua::GeneratePID(), "local function GetEntity() return " + std::to_string(entity) + "; end;", "");
					wi::lua::CompileText(str, script.script);
				}
				if (!script.script.empty())
				{
					wi::lua::RunBinaryData(script.script.data(), script.script.size(), script.filename.c_str());
				}

				if (script.IsPlayingOnlyOnce())
				{
					script.Stop();
				}
			}
		}
		wi::profiler::EndRange(range);
	}
	void Scene::RunSpriteUpdateSystem(wi::jobsystem::context& ctx)
	{
		wi::jobsystem::Dispatch(ctx, (uint32_t)sprites.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {
			Entity entity = sprites.GetEntity(args.jobIndex);
			Sprite& sprite = sprites[args.jobIndex];
			if (sprite.params.isExtractNormalMapEnabled())
			{
				sprite.params.image_subresource = -1;
			}
			else if (sprite.textureResource.IsValid())
			{
				sprite.params.image_subresource = sprite.textureResource.GetTextureSRGBSubresource();
			}
			if (sprite.maskResource.IsValid())
			{
				sprite.params.mask_subresource = sprite.maskResource.GetTextureSRGBSubresource();
			}

			const VideoComponent* videocomponent = videos.GetComponent(entity);
			if (videocomponent != nullptr && videocomponent->videoinstance.IsValid())
			{
				Texture videoTexture = videocomponent->videoinstance.GetCurrentFrameTexture();
				if (videoTexture.IsValid())
				{
					sprite.textureResource.SetTexture(videoTexture);
					sprite.params.image_subresource = videocomponent->videoinstance.GetCurrentFrameTextureSRGBSubresource();
				}
			}

			sprite.Update(dt);
		});
	}
	void Scene::RunFontUpdateSystem(wi::jobsystem::context& ctx)
	{
		aabb_fonts.resize(fonts.GetCount());
		wi::jobsystem::Dispatch(ctx, (uint32_t)fonts.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {
			SpriteFont& font = fonts[args.jobIndex];
			Entity entity = fonts.GetEntity(args.jobIndex);
			const SoundComponent* sound = sounds.GetComponent(entity);
			if (sound != nullptr && sound->soundResource.IsValid())
			{
				font.anim.typewriter.sound = sound->soundResource.GetSound();
				font.anim.typewriter.soundinstance = sound->soundinstance;
			}
			else
			{
				font.anim.typewriter.sound = {};
				font.anim.typewriter.soundinstance = {};
			}
			font.Update(dt);
			aabb_fonts[args.jobIndex] = font.GetAABB();
		});
	}
	void Scene::RunCharacterUpdateSystem(wi::jobsystem::context& ctx)
	{
		if (dt == 0)
			return;

		static const XMVECTOR up = XMVectorSet(0, 1, 0, 0);
		static const XMMATRIX rotY = XMMatrixRotationY(XM_PI);
		static const int max_substeps = 6;

		character_capsules.resize(characters.GetCount());
		for (size_t i = 0; i < characters.GetCount(); ++i)
		{
			const HumanoidComponent* humanoid = humanoids.GetComponent(characters[i].humanoidEntity);
			if (humanoid != nullptr && humanoid->IsRagdollPhysicsEnabled())
			{
				characters[i].SetActive(false);
				continue;
			}
			character_capsules[i] = characters[i].GetCapsule();
		}

		wi::jobsystem::Dispatch(ctx, (uint32_t)characters.GetCount(), 1, [&](wi::jobsystem::JobArgs args) {
			CharacterComponent& character = characters[args.jobIndex];
			Entity entity = characters.GetEntity(args.jobIndex);
			if (character.IsActive())
			{
				uint32_t layer = 0;
				LayerComponent* layercomponent = layers.GetComponent(entity);
				if (layercomponent != nullptr)
				{
					if (layercomponent->GetLayerMask() == ~0u)
					{
						// Note: character cannot occupy all layers because then it will collide with itself
						//	In case when all layers are set (for example when user forgot to specify)
						//	then only the first layer will be used instead
						layercomponent->layerMask = 1;
					}
					layer = layercomponent->GetLayerMask();
				}

				const float fixed_update_fps = character.fixed_update_fps;
				const float timestep = 1.0f / fixed_update_fps;
				const float ground_friction = character.ground_friction;
				const XMVECTOR wall_friction = XMVectorSet(character.ground_friction, 1, character.ground_friction, 1);
				const float water_friction = character.water_friction;
				const float slope_threshold = character.slope_threshold;
				const float leaning_limit = character.leaning_limit;
				const XMVECTOR gravity = XMVectorSet(0, character.gravity * timestep, 0, 0);
				const float delta_to_timestep = timestep / dt;

				if (!character.humanoid_checked)
				{
					// Search for humanoid entity that is either this entity or a child:
					character.humanoid_checked = true;
					if (humanoids.Contains(entity))
					{
						character.humanoidEntity = entity;
					}
					else
					{
						for (size_t i = 0; i < humanoids.GetCount(); ++i)
						{
							Entity humanoidEntity = humanoids.GetEntity(i);
							if (Entity_IsDescendant(humanoidEntity, entity))
							{
								character.humanoidEntity = humanoidEntity;
							}
						}
					}
				}
				const HumanoidComponent* humanoid = humanoids.GetComponent(character.humanoidEntity);
				if (humanoid != nullptr && humanoid->IsRagdollPhysicsEnabled())
					return; // if ragdoll active, don't update character movement

				XMVECTOR velocity = XMLoadFloat3(&character.velocity);
				XMVECTOR inertia = XMLoadFloat3(&character.inertia);
				XMVECTOR facing_next = XMVector3Normalize(XMVectorSetY(XMLoadFloat3(&character.facing_next), 0));
				XMVECTOR facing = XMVector3Normalize(XMVectorSetY(XMLoadFloat3(&character.facing), 0));
				const float facing_correctness = XMVectorGetX(XMVectorSaturate(XMVector3Dot(facing, facing_next)));
				XMVECTOR movement = XMLoadFloat3(&character.movement);
				XMVECTOR position = XMLoadFloat3(&character.position);
				XMVECTOR height = XMVectorSet(0, character.height, 0, 0);
				const bool any_movement = character.movement.x != 0 || character.movement.y != 0 || character.movement.z != 0;

				// Swimming:
				character.swimming = false;
				float swim_offset = 0;
				if (humanoid != nullptr && humanoid->bones[size_t(HumanoidComponent::HumanoidBone::Neck)] != INVALID_ENTITY)
				{
					Entity neck_entity = humanoid->bones[size_t(HumanoidComponent::HumanoidBone::Neck)];
					TransformComponent* neck_transform = transforms.GetComponent(neck_entity);
					if (neck_transform != nullptr)
					{
						XMFLOAT3 neck_pos = neck_transform->GetPosition();
						neck_pos.y += character.water_vertical_offset;
						XMFLOAT3 ocean_pos = GetOceanPosAt(neck_pos);
						float water_distance = ocean_pos.y - neck_pos.y;
						if (water_distance > 0)
						{
							// Ocean is above the neck:
							character.swimming = true;
							swim_offset = water_distance;
						}
						else
						{
							Ray ray(neck_pos, XMFLOAT3(0, 1, 0), 0, 100);
							RayIntersectionResult result = Intersects(ray, FILTER_WATER);
							if (result.entity != INVALID_ENTITY)
							{
								character.swimming = true;
								swim_offset = result.distance;
							}
						}
					}
				}

				character.accumulator += dt;

				const bool timestep_occurred = character.accumulator >= timestep;
				if (timestep_occurred)
				{
					character.ground_intersect = false;
					character.wall_intersect = false;
				}

				// Fixed timestep logic:
				int steps = 0;
				while (character.accumulator >= timestep && steps <= max_substeps)
				{
					steps++;
					XMStoreFloat3(&character.position_prev, position);
					character.accumulator -= timestep;
					if (character.swimming)
					{
						velocity *= water_friction;
					}
					if (character.velocity.y > character.gravity && !character.swimming)
					{
						velocity += gravity;
					}
					velocity += movement;

					position += velocity * timestep;
					position += inertia * delta_to_timestep; // inertia is from moving platforms which are delta velocity from previous frame

					// Check ground:
					Capsule capsule = Capsule(position, position + height, character.width);
					CapsuleIntersectionResult result = Intersects(capsule, FILTER_NAVIGATION_MESH | FILTER_COLLIDER, ~layer);
					if (result.entity != INVALID_ENTITY)
					{
						XMVECTOR collisionNormal = XMLoadFloat3(&result.normal);
						const float slope = XMVectorGetX(XMVector3Dot(collisionNormal, up));
						if (slope > slope_threshold)
						{
							character.ground_intersect = true;
							velocity *= ground_friction;
							position += XMVectorSet(0, result.depth, 0, 0);

							if (std::abs(result.velocity.x) > 0.001f || std::abs(result.velocity.y) > 0.001f || std::abs(result.velocity.z) > 0.001f)
							{
								inertia = XMLoadFloat3(&result.velocity);
							}
							else
							{
								inertia = XMVectorZero();
							}
						}
					}

					// Check wall:
					capsule = Capsule(position, position + height, character.width);
					result = Intersects(capsule, FILTER_NAVIGATION_MESH | FILTER_COLLIDER, ~layer);
					if (result.entity != INVALID_ENTITY)
					{
						XMVECTOR collisionNormal = XMLoadFloat3(&result.normal);
						const float slope = XMVectorGetX(XMVector3Dot(collisionNormal, up));
						if (slope <= slope_threshold)
						{
							character.wall_intersect = true;
							if (!character.ground_intersect)
							{
								velocity *= wall_friction;
							}
							float velocityLen = XMVectorGetX(XMVector3Length(velocity));
							XMVECTOR velocityNormalized = XMVector3Normalize(velocity);
							XMVECTOR undesiredMotion = collisionNormal * XMVector3Dot(velocityNormalized, collisionNormal);
							XMVECTOR desiredMotion = velocityNormalized - undesiredMotion;
							velocity = desiredMotion * velocityLen;
							position += collisionNormal * result.depth;
							inertia = XMVectorZero();
						}
					}

					if (!character.ground_intersect && any_movement)
					{
						// if there is movement requested by input and character is not touching ground or wall, there is still ground friction to not increase velocity without limit
						velocity *= wall_friction;
					}

					// Check character capsules:
					if (!character.IsCharacterToCharacterCollisionDisabled())
					{
						capsule = Capsule(position, position + height, character.width);
						XMFLOAT3 incident_position = XMFLOAT3(0, 0, 0);
						XMFLOAT3 incident_normal = XMFLOAT3(0, 0, 0);
						float penetration_depth = 0;
						for (size_t i = 0; i < character_capsules.size(); ++i)
						{
							if (i == args.jobIndex)
								continue;
							if (!characters[i].IsActive())
								continue;
							if (characters[i].IsCharacterToCharacterCollisionDisabled())
								continue;
							if (capsule.intersects(character_capsules[i], incident_position, incident_normal, penetration_depth))
							{
								XMVECTOR collisionNormal = XMLoadFloat3(&incident_normal);
								float velocityLen = XMVectorGetX(XMVector3Length(velocity));
								XMVECTOR velocityNormalized = XMVector3Normalize(velocity);
								XMVECTOR undesiredMotion = collisionNormal * XMVector3Dot(velocityNormalized, collisionNormal);
								XMVECTOR desiredMotion = velocityNormalized - undesiredMotion;
								velocity = desiredMotion * velocityLen;
								position += collisionNormal * penetration_depth;
								inertia = XMVectorZero();
								break;
							}
						}
					}

				}
				character.accumulator = clamp(character.accumulator, 0.0f, timestep);
				character.alpha = character.accumulator / timestep;

				position += XMVectorSet(0, swim_offset, 0, 0);

				const float horizontal_velocity_length = XMVectorGetX(XMVector3Length(XMVectorSetY(velocity, 0)));

				// Smooth facing:
				float faceangle = -wi::math::GetAngleSigned(facing_next, facing, up);
				const float turning_speed = clamp(character.turning_speed * dt, 0.0f, std::abs(faceangle));
				if (faceangle < 0)
				{
					facing = XMVector3Rotate(facing, XMQuaternionNormalize(XMQuaternionRotationNormal(up, -turning_speed)));
				}
				else if (faceangle > 0)
				{
					facing = XMVector3Rotate(facing, XMQuaternionNormalize(XMQuaternionRotationNormal(up, turning_speed)));
				}
				facing = XMVectorSetY(facing, 0);
				facing = XMVector3Normalize(facing);
				XMStoreFloat3(&character.facing, facing);

				// Smooth leaning:
				const float turn_leaning = clamp(faceangle / XM_PI * horizontal_velocity_length * facing_correctness, -leaning_limit, leaning_limit);
				character.leaning_next = lerp(character.leaning_next, turn_leaning, dt * 5);
				character.leaning = lerp(character.leaning, character.leaning_next, dt * 5);

				character.anim_timer = 0; // default 0 but overridden if there is valid anim

				// Simple animation blending:
				for (Entity animEntity : character.animations)
				{
					AnimationComponent* animation = animations.GetComponent(animEntity);
					if (animation == nullptr)
						continue;
					if (animEntity == character.currentAnimation)
					{
						if (character.reset_anim)
						{
							character.reset_anim = false;
							animation->timer = animation->start;
						}
						animation->amount = clamp(animation->amount + dt, 0.0f, character.anim_amount);
						animation->Play();
						character.anim_ended = animation->timer >= animation->end;
						character.anim_timer = animation->timer;
					}
					else
					{
						animation->amount = clamp(animation->amount - dt, 0.0f, 0.1f);
						if (animation->amount <= 0)
						{
							animation->Stop();
						}
					}
				}

				// Try to put water ripple under character:
				if (horizontal_velocity_length > 0.01)
				{
					XMFLOAT3 ocean_pos = GetOceanPosAt(character.position);
					if (character.position.y < ocean_pos.y)
					{
						PutWaterRipple(XMFLOAT3(character.position.x, ocean_pos.y, character.position.z));
					}
					else
					{
						Capsule capsule = Capsule(position, position + height, character.width);
						CapsuleIntersectionResult result = Intersects(capsule, FILTER_WATER);
						if (result.entity != INVALID_ENTITY)
						{
							PutWaterRipple(result.position);
						}
					}
				}

				XMStoreFloat3(&character.position, position);
				XMStoreFloat3(&character.velocity, velocity);
				XMStoreFloat3(&character.inertia, inertia);
				character.movement = XMFLOAT3(0, 0, 0);

				if (character.pathfinding_thread == nullptr && character.process_goal)
				{
					character.pathfinding_thread = std::make_shared<CharacterComponent::PathfindingThreadContext>();
				}
				if (character.pathfinding_thread)
				{
					if (AtomicLoad(&character.pathfinding_thread->process_goal_completed) != 0)
					{
						AtomicAnd(&character.pathfinding_thread->process_goal_completed, 0);
						std::swap(character.pathfinding_thread->pathquery_work, character.pathquery);
					}
					if (character.process_goal && character.voxelgrid != nullptr && !wi::jobsystem::IsBusy(character.pathfinding_thread->ctx))
					{
						character.process_goal = false;
						character.pathfinding_thread->ctx.priority = wi::jobsystem::Priority::Low;
						wi::jobsystem::Execute(character.pathfinding_thread->ctx, [&](wi::jobsystem::JobArgs args) {
							character.pathfinding_thread->pathquery_work.process(character.position, character.goal, *character.voxelgrid);
							AtomicOr(&character.pathfinding_thread->process_goal_completed, 1);
							});
					}
				}
			}

			// Apply character transformation on transform component:
			//	This gets applied even on inactive characters
			TransformComponent* transform = transforms.GetComponent(entity);
			if (transform != nullptr)
			{
				XMMATRIX facing_rot = XMMatrixLookToLH(XMVectorZero(), XMLoadFloat3(&character.facing), up);
				facing_rot = XMMatrixInverse(nullptr, facing_rot);

				XMVECTOR quat = XMQuaternionRotationMatrix(facing_rot * rotY);
				XMStoreFloat4(&transform->rotation_local, quat);
				transform->RotateRollPitchYaw(XMFLOAT3(0, 0, character.leaning * XM_PI));

				transform->scale_local = XMFLOAT3(character.scale, character.scale, character.scale);

				transform->translation_local = character.GetPositionInterpolated();

				XMVECTOR offset = XMLoadFloat3(&character.relative_offset);
				offset = XMVector3TransformNormal(offset, facing_rot);

				const float shake_timer_decay = std::exp(-character.shake_decay * character.shake_timer);
				const float shake_intesity_horizontal = character.shake_horizontal * shake_timer_decay;
				const float shake_intesity_vertical = character.shake_vertical * shake_timer_decay;
				if (shake_intesity_horizontal > 0.001f || shake_intesity_vertical > 0.001f)
				{
					offset += XMVectorSet(
						shake_intesity_horizontal * std::sin(character.shake_frequency * character.shake_timer),
						shake_intesity_vertical * std::sin(character.shake_frequency * -character.shake_timer),
						shake_intesity_horizontal * std::cos(character.shake_frequency * character.shake_timer),
						0
					);
				}

				transform->Translate(offset);

				transform->SetDirty();
			}

			character.shake_timer += dt;

		});
		wi::jobsystem::Wait(ctx);

		character_dedicated_shadows.clear();
		for (size_t i = 0; i < characters.GetCount(); ++i)
		{
			if (characters[i].IsDedicatedShadow())
			{
				Sphere sphere = characters[i].GetCapsule().getSphere();
				if (camera.frustum.CheckSphere(sphere.center, sphere.radius)) // only take dedicated shadow for main camera view
				{
					character_dedicated_shadows.push_back(sphere);
				}
			}
		}
	}
	void Scene::RunSplineUpdateSystem(wi::jobsystem::context& ctx)
	{
		ScopedCPUProfiling("Spline Update");

		// On the main thread, check if any of them require mesh component, etc:
		for (size_t i = 0; i < splines.GetCount(); ++i)
		{
			SplineComponent& spline = splines[i];
			Entity entity = splines.GetEntity(i);
			if (spline.mesh_generation_subdivision > 0 && !meshes.Contains(entity))
			{
				meshes.Create(entity).SetDoubleSided(true);
			}
			if (spline.mesh_generation_subdivision > 0 && !materials.Contains(entity))
			{
				materials.Create(entity);
			}
			if (spline.mesh_generation_subdivision > 0 && !objects.Contains(entity))
			{
				objects.Create(entity).meshID = entity;
			}
		}

		wi::jobsystem::Dispatch(ctx, (uint32_t)splines.GetCount(), small_subtask_groupsize, [&](wi::jobsystem::JobArgs args) {
			SplineComponent& spline = splines[args.jobIndex];
			Entity entity = splines.GetEntity(args.jobIndex);

			bool dirty = spline.prev_mesh_generation_subdivision != spline.mesh_generation_subdivision;
			dirty |= spline.prev_mesh_generation_vertical_subdivision != spline.mesh_generation_vertical_subdivision;
			dirty |= spline.prev_mesh_generation_nodes != (int)spline.spline_node_entities.size();
			dirty |= spline.prev_looped != spline.IsLooped();
			dirty |= spline.prev_width != spline.width;
			dirty |= spline.prev_rotation != spline.rotation;

			bool dirty_terrain = spline.prev_terrain_modifier_amount != spline.terrain_modifier_amount;
			dirty_terrain |= spline.prev_terrain_pushdown != spline.terrain_pushdown;
			dirty_terrain |= spline.prev_terrain_texture_falloff != spline.terrain_texture_falloff;
			dirty_terrain |= spline.prev_terrain_generation_nodes != (int)spline.spline_node_entities.size();
			dirty_terrain |= spline.prev_looped != spline.IsLooped();
			dirty_terrain |= spline.prev_width != spline.width;
			dirty_terrain |= spline.prev_rotation != spline.rotation;

			spline.prev_width = spline.width;
			spline.prev_rotation = spline.rotation;
			spline.prev_looped = spline.IsLooped();

			spline.spline_node_transforms.resize(spline.spline_node_entities.size());

			if (materials.Contains(entity))
			{
				spline.materialEntity = entity;
			}
			else
			{
				spline.materialEntity = INVALID_ENTITY;
			}

			// BEFORE mesh update: LOCAL space transform (because mesh will be also transformed by ObjectComponent instance)
			spline.precomputed_total_distance = 0;
			for (size_t i = 0; i < spline.spline_node_entities.size(); ++i)
			{
				Entity node_entity = spline.spline_node_entities[i];
				const TransformComponent* node_transform = transforms.GetComponent(node_entity);
				if (node_transform != nullptr)
				{
					dirty |= node_transform->IsDirty(); // if any transform was dirty, it will force mesh regeneration
					dirty_terrain |= node_transform->IsDirty(); // if any transform was dirty, it will force terrain regeneration
					spline.spline_node_transforms[i] = *node_transform;

					// Force update in local space:
					spline.spline_node_transforms[i].SetDirty();
					spline.spline_node_transforms[i].UpdateTransform();
					spline.spline_node_transforms[i].ApplyTransform();
				}
			}

			spline.SetDirty(dirty);
			spline.dirty_terrain |= dirty_terrain; // flag removal only by terrain gen

			// Mesh generation:
			if (dirty && spline.spline_node_transforms.size() > 1)
			{
				if (spline.mesh_generation_subdivision > 0)
				{
					MeshComponent* mesh = meshes.GetComponent(entity);
					if (mesh != nullptr)
					{
						spline.PrecomputeSplineNodeDistances(); // local space
						spline.prev_mesh_generation_subdivision = spline.mesh_generation_subdivision;
						spline.prev_mesh_generation_vertical_subdivision = spline.mesh_generation_vertical_subdivision;
						spline.prev_mesh_generation_nodes = (int)spline.spline_node_entities.size();

						const size_t segmentCount = (spline.spline_node_transforms.size() - 1) * (size_t)spline.mesh_generation_subdivision;
						const int verticalSegments = std::max(0, spline.mesh_generation_vertical_subdivision + 3);
						mesh->vertex_positions.clear();
						mesh->vertex_normals.clear();
						mesh->vertex_tangents.clear();
						mesh->vertex_uvset_0.clear();
						mesh->indices.clear();
						size_t vertexCount;
						size_t indexCount;
						if (spline.mesh_generation_vertical_subdivision == 0)
						{
							vertexCount = segmentCount * 2;
							indexCount = (segmentCount - 1) * 6;
						}
						else
						{
							vertexCount = segmentCount * verticalSegments;
							indexCount = (segmentCount - 1) * (verticalSegments - 1) * 6;
						}
						mesh->vertex_positions.reserve(vertexCount);
						mesh->vertex_normals.reserve(vertexCount);
						mesh->vertex_tangents.reserve(vertexCount);
						mesh->vertex_uvset_0.reserve(vertexCount);
						mesh->indices.reserve(indexCount);
						TransformComponent eval;
						XMVECTOR prevRIGHT = XMVectorZero();
						XMVECTOR prevLEFT = XMVectorZero();
						XMVECTOR prevPLANE = XMVectorZero();
						XMVECTOR prevPLANENORMAL = XMVectorZero();
						XMVECTOR prevMID = XMVectorZero();
						float dist = 0;
						for (size_t i = 0; i < segmentCount; ++i)
						{
							float t = float(i) / float(segmentCount - 1);
							const XMMATRIX M = spline.EvaluateSplineAt(t);
							XMStoreFloat4x4(&eval.world, M);

							const XMVECTOR P = eval.GetPositionV();
							const XMVECTOR T = XMVector3Normalize(eval.GetForwardV());
							const XMVECTOR Q = XMQuaternionRotationAxis(T, spline.rotation);
							const XMVECTOR R = XMVector3Rotate(eval.GetRightV() * spline.width, Q);
							const XMVECTOR N = XMVector3Normalize(XMVector3Rotate(eval.GetUpV(), Q));

							XMVECTOR currentRIGHT = P + R;
							XMVECTOR currentLEFT = P - R;
							static bool correction = true;
							if (correction && i > 0)
							{
								// Attempting to fix backturn self intersection:
								//	The current segment is not allowed to go behind the previous segment plane
								//	TODO: improve this more
								float dpRIGHT = XMVectorGetX(XMPlaneDotCoord(prevPLANE, currentRIGHT));
								float dpLEFT = XMVectorGetX(XMPlaneDotCoord(prevPLANE, currentLEFT));
								if (dpRIGHT < 0)
								{
									currentRIGHT = prevRIGHT;
								}
								if (dpLEFT < 0)
								{
									currentLEFT = prevLEFT;
								}
							}
							prevRIGHT = currentRIGHT;
							prevLEFT = currentLEFT;
							const XMVECTOR currentMID = XMVectorLerp(currentRIGHT, currentLEFT, 0.5f);
							prevPLANE = XMPlaneFromPointNormal(currentMID, XMVector3Normalize(XMVector3Cross(N, currentRIGHT - currentLEFT)));

							const float width = wi::math::Distance(currentRIGHT, currentLEFT);
							if (i > 0)
							{
								dist += wi::math::Distance(prevMID, currentMID) / std::max(0.01f, width);
							}
							prevMID = currentMID;

							if (spline.mesh_generation_vertical_subdivision == 0)
							{
								// No vertical subdivision, create simple plane (road):
								const uint32_t startVertex = (uint32_t)mesh->vertex_positions.size();

								XMStoreFloat3(&mesh->vertex_positions.emplace_back(), currentRIGHT);
								XMStoreFloat3(&mesh->vertex_positions.emplace_back(), currentLEFT);

								XMStoreFloat3(&mesh->vertex_normals.emplace_back(), N);
								XMStoreFloat3(&mesh->vertex_normals.emplace_back(), N);

								XMStoreFloat4(&mesh->vertex_tangents.emplace_back(), XMVectorSetW(T, 1));
								XMStoreFloat4(&mesh->vertex_tangents.emplace_back(), XMVectorSetW(T, 1));

								mesh->vertex_uvset_0.push_back(XMFLOAT2(0, dist));
								mesh->vertex_uvset_0.push_back(XMFLOAT2(1, dist));

								if (i < segmentCount - 1)
								{
									mesh->indices.push_back(startVertex + 0);
									mesh->indices.push_back(startVertex + 1);
									mesh->indices.push_back(startVertex + 2);
									mesh->indices.push_back(startVertex + 2);
									mesh->indices.push_back(startVertex + 1);
									mesh->indices.push_back(startVertex + 3);
								}
							}
							else
							{
								// Vertical subdivision, corridoor, tunnel:
								for (int j = 0; j < verticalSegments; ++j)
								{
									const uint32_t startVertex = (uint32_t)mesh->vertex_positions.size();
									const float percenta = float(j) / float(verticalSegments - 1);
									const float alpha = percenta * XM_2PI + spline.rotation;
									const float sina = std::sin(alpha);
									const float cosa = std::cos(alpha);

									XMVECTOR A = XMVector3Transform(XMVectorSet(-sina, cosa, 0, 1) * width * 0.5f, M);
									XMStoreFloat3(&mesh->vertex_positions.emplace_back(), A);
									XMStoreFloat3(&mesh->vertex_normals.emplace_back(), XMVector3Normalize(A - P));
									XMStoreFloat4(&mesh->vertex_tangents.emplace_back(), XMVectorSetW(T, 1));
									mesh->vertex_uvset_0.push_back(XMFLOAT2(percenta, dist));

									if ((i < (segmentCount - 1)) && (j < (verticalSegments - 1)))
									{
										mesh->indices.push_back(startVertex + 0);
										mesh->indices.push_back(startVertex + 1);
										mesh->indices.push_back(startVertex + verticalSegments);
										mesh->indices.push_back(startVertex + verticalSegments);
										mesh->indices.push_back(startVertex + 1);
										mesh->indices.push_back(startVertex + verticalSegments + 1);
									}
								}
							}
						}
						if (mesh->subsets.empty())
						{
							mesh->subsets.emplace_back().materialID = entity;
						}
						if (spline.IsLooped() && mesh->vertex_positions.size() > 2)
						{
							// force snap end segments onto start segments:
							if (spline.mesh_generation_vertical_subdivision == 0)
							{
								// No vertical subdivision, create simple plane (road):
								mesh->vertex_positions[mesh->vertex_positions.size() - 2] = mesh->vertex_positions[0];
								mesh->vertex_positions[mesh->vertex_positions.size() - 1] = mesh->vertex_positions[1];
							}
							else
							{
								// Vertical subdivision, corridoor, tunnel:
								for (int j = 0; j < verticalSegments; ++j)
								{
									mesh->vertex_positions[j] = mesh->vertex_positions[mesh->vertex_positions.size() - verticalSegments + j];
								}
							}
						}
						MeshComponent::MeshSubset& subset = mesh->subsets.front();
						subset.indexCount = (uint32_t)mesh->indices.size();
						subset.indexOffset = 0;
						assert(vertexCount == mesh->vertex_positions.size());
						assert(indexCount == mesh->indices.size());
						mesh->CreateRenderData();
					}
					ObjectComponent* object = objects.GetComponent(entity);
					if (object != nullptr)
					{
						object->SetRenderable(true);
					}
					RigidBodyPhysicsComponent* rigidbody = rigidbodies.GetComponent(entity);
					if (rigidbody != nullptr)
					{
						rigidbody->physicsobject = {}; // recreate
					}
				}
				else
				{
					ObjectComponent* object = objects.GetComponent(entity);
					if (object != nullptr)
					{
						object->SetRenderable(false);
					}
				}
			}

			// AFTER mesh generation, parented update:
			spline.precomputed_total_distance = 0;
			for (size_t i = 0; i < spline.spline_node_entities.size(); ++i)
			{
				Entity node_entity = spline.spline_node_entities[i];
				const TransformComponent* node_transform = transforms.GetComponent(node_entity);
				if (node_transform != nullptr)
				{
					XMStoreFloat4x4(&spline.spline_node_transforms[i].world, ComputeEntityMatrixRecursive(node_entity));
					spline.spline_node_transforms[i].ApplyTransform();
				}
			}

			spline.PrecomputeSplineNodeDistances(); // world space

			// Compute AABB:
			if (dirty || (spline.dirty_terrain && spline.terrain_modifier_amount > 0))
			{
				spline.PrecomputeSplineBounds(4);
			}

		});
		wi::jobsystem::Wait(ctx);
	}

	// GGMAX diag (temp, FPS-plummet hunt): where does Scene::Intersects spend its time —
	// read via the game harness GET_PERF_DATA "RAYS2:" line, running totals.
	std::atomic<unsigned long long> gg_dbg_isect_calls{ 0 };
	std::atomic<unsigned long long> gg_dbg_isect_objects{ 0 };    // objects iterated (AABB loop)
	std::atomic<unsigned long long> gg_dbg_isect_aabbpass{ 0 };   // objects passing AABB+filter -> per-triangle stage
	std::atomic<unsigned long long> gg_dbg_isect_tris{ 0 };       // triangles actually tested
	std::atomic<unsigned long long> gg_dbg_isect_skintris{ 0 };   // ...of which CPU-skinned

	// GGMAX 3.159 (BR-0009 round 2, m2): EXACT ray walk over a wiTerrain chunk's LOD0 grid, so terrain chunks need no
	// CPU triangle pick BVH (4.46 MB and 36 ms per chunk at chunk_width 128+3; wi::terrain::gg_terrain_pick_bvh).
	// A chunk's LOD0 is the wiTerrain ChunkIndices grid: quad (x,z) = triangles 2*(x*Q+z) and +1 (x outer, z inner),
	// vertex (x,z) = index x + z*W on an exact XZ lattice, and both triangles of a quad lie inside the quad's XZ cell.
	// A hit's XZ therefore lies in its triangle's cell, so testing the two triangles of every cell the ray's XZ
	// projection crosses finds exactly the hits the BVH (LOD0) finds - with the SAME per-triangle code.
	// Debug: gg_terrain_pick_mode 0 = normal (BVH if built, else grid walk, else brute force), 1 = force the walk on
	// terrain grids even if a BVH exists, 2 = force brute force on terrain grids (harness TERRAIN_PICK_SELFTEST).
	int gg_terrain_pick_mode = 0;
	std::atomic<unsigned long long> gg_dbg_isect_gridwalks{ 0 };  // terrain chunk candidates resolved by the grid walk
	std::atomic<unsigned long long> gg_dbg_isect_gridcells{ 0 };  // grid cells visited (2 triangles each)

	struct GGTerrainGrid
	{
		int Q = 0;                 // quads per side (chunk_width - 1)
		float x0 = 0, z0 = 0;      // local XZ of vertex (0,0)
		float step = 0;            // vertex spacing (chunk_scale)
		float ymin = 0, ymax = 0;  // local height range (mesh AABB)
		uint32_t indexOffset = 0;  // LOD0 subset index offset
	};

	// The gate. True only for a wiTerrain chunk (FILTER_TERRAIN object) whose mesh LOD0 is the ChunkIndices grid on an
	// exact lattice and whose object transform is a pure translation (local ray t == world distance, so the
	// front-to-back early-outs can compare against world distances). Anything else keeps the stock path.
	static bool gg_GetTerrainGrid(const ObjectComponent& object, const MeshComponent& mesh, const XMFLOAT4X4& M, GGTerrainGrid& g)
	{
		if ((object.GetFilterMask() & wi::enums::FILTER_TERRAIN) == 0)
			return false;
		constexpr int W = wi::terrain::chunk_width;
		constexpr int Q = W - 1;
		if (mesh.vertex_positions.size() != size_t(W) * size_t(W))
			return false;
		if (mesh.subsets_per_lod != 1 || mesh.subsets.empty())
			return false;
		const MeshComponent::MeshSubset& s = mesh.subsets[0];
		if (s.indexCount != uint32_t(Q) * uint32_t(Q) * 6u)
			return false;
		if (size_t(s.indexOffset) + size_t(s.indexCount) > mesh.indices.size())
			return false;
		auto quadOK = [&](int x, int z)
		{
			const uint32_t* t = mesh.indices.data() + s.indexOffset + size_t(x * Q + z) * 6;
			const uint32_t LL = uint32_t(x + z * W), LR = LL + 1, TL = LL + uint32_t(W), TR = TL + 1;
			return t[0] == TL && t[1] == LL && t[2] == LR && t[3] == TL && t[4] == LR && t[5] == TR;
		};
		if (!quadOK(0, 0) || !quadOK(1, 0) || !quadOK(0, 1) || !quadOK(Q - 1, Q - 1))
			return false;
		const float mt = 1e-5f;
		if (std::abs(M._11 - 1) > mt || std::abs(M._22 - 1) > mt || std::abs(M._33 - 1) > mt ||
			std::abs(M._12) > mt || std::abs(M._13) > mt || std::abs(M._21) > mt ||
			std::abs(M._23) > mt || std::abs(M._31) > mt || std::abs(M._32) > mt)
			return false;
		const XMFLOAT3& p0 = mesh.vertex_positions[0];
		const float step = mesh.vertex_positions[1].x - p0.x;
		if (!(step > 0))
			return false;
		const float tol = step * 1e-4f;
		const XMFLOAT3& pl = mesh.vertex_positions[size_t(W) * size_t(W) - 1];
		if (std::abs((mesh.vertex_positions[W].z - p0.z) - step) > tol ||
			std::abs(mesh.vertex_positions[W].x - p0.x) > tol ||
			std::abs(pl.x - (p0.x + Q * step)) > tol * Q ||
			std::abs(pl.z - (p0.z + Q * step)) > tol * Q)
			return false;
		g.Q = Q;
		g.x0 = p0.x;
		g.z0 = p0.z;
		g.step = step;
		g.ymin = mesh.aabb._min.y;
		g.ymax = mesh.aabb._max.y;
		g.indexOffset = s.indexOffset;
		return true;
	}

	// GGMAX 3.159: the same BVH / walk / brute-force choice the ray Intersects functions make, for diagnostics
	// (harness RAY_COST, which must not report walked chunks as brute-forced triangles).
	bool gg_TerrainPickUsesWalk(const ObjectComponent& object, const MeshComponent& mesh, const XMFLOAT4X4& M)
	{
		GGTerrainGrid g;
		if (!gg_GetTerrainGrid(object, mesh, M, g))
			return false;
		const bool usebvh = mesh.bvh.IsValid() && gg_terrain_pick_mode == 0;
		return !usebvh && gg_terrain_pick_mode != 2;
	}

	// Walks the local ray segment [0, tLimit] across the grid COLUMN BY COLUMN along the dominant XZ axis, in increasing
	// t, calling cell(tri0) for every cell (triangles tri0, tri0+1) the segment crosses in that column, with a one-cell
	// margin on the minor axis (covers float rounding, exact corner/edge crossings). A (near-)vertical ray visits the
	// 3x3 cells around its XZ. cell() returning true stops at once (IntersectsFirst). Before each column, stop(tSafe)
	// is asked with a conservative entry distance: every hit in this or a later column is at t >= tSafe, so a caller
	// holding a closer hit can stop (front-to-back early-out). The box clip is a robust slab test: a zero direction
	// component (every editor snap ray has D.y == 0) is a parallel in/out test, never 0 * inf.
	template<typename CellFn, typename StopFn>
	static void gg_TerrainGridWalk(const GGTerrainGrid& g, const XMFLOAT3& O, const XMFLOAT3& D, float tLimit, CellFn&& cell, StopFn&& stop)
	{
		const float pad = g.step * 1e-3f;
		const float boxMin[3] = { g.x0 - pad, g.ymin - pad - std::abs(g.ymin) * 1e-5f, g.z0 - pad };
		const float boxMax[3] = { g.x0 + float(g.Q) * g.step + pad, g.ymax + pad + std::abs(g.ymax) * 1e-5f, g.z0 + float(g.Q) * g.step + pad };
		const float o[3] = { O.x, O.y, O.z };
		const float d[3] = { D.x, D.y, D.z };
		float t0 = 0.0f;
		float t1 = tLimit;
		for (int a = 0; a < 3; ++a)
		{
			if (std::abs(d[a]) < 1e-12f)
			{
				if (!(o[a] >= boxMin[a] && o[a] <= boxMax[a]))
					return; // parallel to this slab and outside it (also rejects NaN)
				continue;
			}
			const float inv = 1.0f / d[a];
			float ta = (boxMin[a] - o[a]) * inv;
			float tb = (boxMax[a] - o[a]) * inv;
			if (ta > tb)
				std::swap(ta, tb);
			t0 = std::max(t0, ta);
			t1 = std::min(t1, tb);
			if (!(t0 <= t1))
				return; // misses the box (also rejects NaN)
		}

		const float invStep = 1.0f / g.step;
		const float uA = (O.x + D.x * t0 - g.x0) * invStep;
		const float vA = (O.z + D.z * t0 - g.z0) * invStep;
		const float du = D.x * invStep; // cells per unit t
		const float dv = D.z * invStep;
		const int Qm1 = g.Q - 1;
		auto clampi = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };
		const bool majorU = std::abs(du) >= std::abs(dv);
		const float dM = majorU ? du : dv;
		const float dm = majorU ? dv : du;
		const float mA = majorU ? uA : vA;
		const float nA = majorU ? vA : uA;
		unsigned long long cells = 0;
		auto visit = [&](int c, int r) -> bool // c = major-axis index, r = minor-axis index
		{
			const int x = majorU ? c : r;
			const int z = majorU ? r : c;
			cells++;
			return cell(uint32_t(2 * (x * g.Q + z)));
		};
		auto slack = [&](float t) { return 1e-3f * g.step + std::abs(t) * 1e-5f; };

		if (std::abs(dM) * (t1 - t0) < 1e-4f)
		{
			// (near-)vertical ray: the whole segment sits over one XZ point
			if (!stop(t0 - slack(t0)))
			{
				const int cu = (int)std::floor(uA);
				const int cv = (int)std::floor(vA);
				bool done = false;
				for (int x = clampi(cu - 1, 0, Qm1); x <= clampi(cu + 1, 0, Qm1) && !done; ++x)
				{
					for (int z = clampi(cv - 1, 0, Qm1); z <= clampi(cv + 1, 0, Qm1) && !done; ++z)
					{
						cells++;
						done = cell(uint32_t(2 * (x * g.Q + z)));
					}
				}
			}
			gg_dbg_isect_gridcells.fetch_add(cells, std::memory_order_relaxed);
			return;
		}

		const int s = dM > 0 ? 1 : -1;
		const float mB = mA + dM * (t1 - t0);
		// One extra column at EACH end (review fix): mA/mB carry a few ulps of rounding, so a steep ray entering or
		// leaving within ~1e-4 units of a grid line could otherwise skip its true first/last column - and on a
		// continuous heightfield a hit lost there is not found in the neighbour. ~12 extra triangle tests per walk.
		int c = clampi((int)std::floor(mA) - s, 0, Qm1);
		const int cEnd = clampi((int)std::floor(mB) + s, 0, Qm1);
		float tPrev = t0; // the early-out uses the PREVIOUS column's computed entry: always at/before this column's true entry
		for (;;)
		{
			// t range of the segment inside column c (major coordinate within [c, c+1])
			const float mEnter = s > 0 ? std::max(float(c), mA) : std::min(float(c + 1), mA);
			const float mExit = s > 0 ? std::min(float(c + 1), mB) : std::max(float(c), mB);
			const float tEnter = t0 + (mEnter - mA) / dM;
			const float tExit = t0 + (mExit - mA) / dM;
			// Review fix: tEnter inherits mA's rounding scaled by 1/|dM| (large on steep rays), so testing it directly was
			// not conservative. The previous column's entry is a whole cell earlier - far beyond any rounding.
			if (stop(tPrev - slack(tPrev)))
				break;
			tPrev = std::max(tPrev, tEnter);
			const float nEnter = nA + dm * (tEnter - t0);
			const float nExit = nA + dm * (tExit - t0);
			const int rLo = clampi((int)std::floor(std::min(nEnter, nExit)) - 1, 0, Qm1);
			const int rHi = clampi((int)std::floor(std::max(nEnter, nExit)) + 1, 0, Qm1);
			bool done = false;
			for (int r = rLo; r <= rHi; ++r)
			{
				if (visit(c, r))
				{
					done = true;
					break;
				}
			}
			if (done || c == cEnd)
				break;
			c += s;
		}
		gg_dbg_isect_gridcells.fetch_add(cells, std::memory_order_relaxed);
	}

	Scene::RayIntersectionResult Scene::Intersects(const Ray& ray, uint32_t filterMask, uint32_t layerMask, uint32_t lod) const
	{
		RayIntersectionResult result;

		gg_dbg_isect_calls.fetch_add(1, std::memory_order_relaxed);

		const XMVECTOR rayOrigin = XMLoadFloat3(&ray.origin);
		const XMVECTOR rayDirection = XMVector3Normalize(XMLoadFloat3(&ray.direction));

		if ((filterMask & FILTER_COLLIDER) && collider_bvh.IsValid())
		{
			collider_bvh.Intersects(ray, 0, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				if ((collider.layerMask & layerMask) == 0)
					return;

				float dist = 0;
				XMFLOAT3 direction = {};
				bool intersects = false;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					intersects = ray.intersects(collider.sphere, dist, direction);
					break;
				case ColliderComponent::Shape::Capsule:
					intersects = ray.intersects(collider.capsule, dist, direction);
					break;
				case ColliderComponent::Shape::Plane:
					intersects = ray.intersects(collider.plane, dist, direction);
					break;
				}

				if (intersects)
				{
					if (dist < result.distance)
					{
						result.distance = dist;
						result.bary = {};
						result.entity = colliders.GetEntity(collider_index);
						result.normal = direction;
						result.uv = {};
						result.velocity = {};
						XMStoreFloat3(&result.position, rayOrigin + rayDirection * dist);
						result.subsetIndex = -1;
						result.vertexID0 = 0;
						result.vertexID1 = 0;
						result.vertexID2 = 0;
					}
				}
			});
		}

		if (filterMask & FILTER_OBJECT_ALL)
		{
			const size_t objectCount = std::min(objects.GetCount(), aabb_objects.size());
			gg_dbg_isect_objects.fetch_add((unsigned long long)objectCount, std::memory_order_relaxed);

			// GGMAX 1.68: collect AABB-passing candidates with their ray-entry distance and
			// process them FRONT TO BACK, breaking as soon as the best hit found so far is
			// closer than the next candidate's AABB entry — a ray that hits nearby geometry
			// no longer pays per-triangle (worst case CPU-skinned) tests for everything
			// behind it. Hidden objects are skipped entirely (DX11 fork parity: "Do not
			// Pick from hidden objects"), which also removes hidden HUD/pool meshes with
			// degenerate world-sized AABBs that taxed EVERY ray from ANY direction.
			// Entry distances are scaled to world units so the break test is valid even
			// for callers that pass unnormalized ray directions.
			struct GGRayCandidate { float t; uint32_t objectIndex; };
			static thread_local wi::vector<GGRayCandidate> gg_candidates;
			gg_candidates.clear();
			const float gg_dirlen_world = XMVectorGetX(XMVector3Length(XMLoadFloat3(&ray.direction)));
			const XMFLOAT3 gg_ro = ray.origin;
			const XMFLOAT3 gg_ri = ray.direction_inverse;

			for (size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
			{
				const AABB& aabb = aabb_objects[objectIndex];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				if (!ray.intersects(aabb))
					continue;

				const ObjectComponent& object = objects[objectIndex];
				if (object.meshID == INVALID_ENTITY)
					continue;
				if (!object.IsRenderable() && (object.GetFilterMask() & FILTER_NAVIGATION_MESH) == 0)
					continue; // GGMAX 1.68: DX11 parity — do not pick hidden objects
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;
				if (meshes.GetComponent(object.meshID) == nullptr)
					continue;

				// conservative world-space AABB entry distance (0 when inside/degenerate —
				// an UNDERestimate can only cost speed, never a missed hit)
				const XMFLOAT3 MIN = aabb.getMin();
				const XMFLOAT3 MAX = aabb.getMax();
				float t1 = (MIN.x - gg_ro.x) * gg_ri.x;
				float t2 = (MAX.x - gg_ro.x) * gg_ri.x;
				float tmin = std::min(t1, t2);
				t1 = (MIN.y - gg_ro.y) * gg_ri.y;
				t2 = (MAX.y - gg_ro.y) * gg_ri.y;
				tmin = std::max(tmin, std::min(t1, t2));
				t1 = (MIN.z - gg_ro.z) * gg_ri.z;
				t2 = (MAX.z - gg_ro.z) * gg_ri.z;
				tmin = std::max(tmin, std::min(t1, t2));
				tmin *= gg_dirlen_world;
				if (!(tmin > 0.0f) || !(tmin < std::numeric_limits<float>::max()))
					tmin = 0.0f; // NaN/inf/inside -> process first, never skip

				GGRayCandidate cand;
				cand.t = tmin;
				cand.objectIndex = (uint32_t)objectIndex;
				gg_candidates.push_back(cand);
			}

			std::sort(gg_candidates.begin(), gg_candidates.end(),
				[](const GGRayCandidate& a, const GGRayCandidate& b) { return a.t < b.t; });

			for (size_t gg_ci = 0; gg_ci < gg_candidates.size(); ++gg_ci)
			{
				// front-to-back early out: nothing further along the ray can beat this hit
				if (result.distance < gg_candidates[gg_ci].t)
					break;

				const size_t objectIndex = (size_t)gg_candidates[gg_ci].objectIndex;
				const ObjectComponent& object = objects[objectIndex];
				const MeshComponent* mesh = meshes.GetComponent(object.meshID);

				gg_dbg_isect_aabbpass.fetch_add(1, std::memory_order_relaxed);

				const Entity entity = objects.GetEntity(objectIndex);
				const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
				const XMMATRIX objectMatPrev = XMLoadFloat4x4(&matrix_objects_prev[objectIndex]);
				const XMMATRIX objectMat_Inverse = XMMatrixInverse(nullptr, objectMat);
				const XMVECTOR rayOrigin_local = XMVector3Transform(rayOrigin, objectMat_Inverse);
				const XMVECTOR rayDirection_local = XMVector3Normalize(XMVector3TransformNormal(rayDirection, objectMat_Inverse));
				const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;

				// GGMAX: memoize CPU vertex skinning across the triangle loop. A mesh with a live
				// armature has no BVH, so a ray entering its AABB brute-force tests EVERY triangle,
				// and shared vertices were re-skinned once per referencing triangle corner (~6x per
				// vertex; 4-8 matrix transposes+transforms each). One crosshair ray through a
				// ~20k-tri corpse measured ~18 ms — the "look down at a dead character" FPS
				// plummet. Skin each vertex once per candidate instead: generation-stamped
				// thread_local scratch, no semantic change, POLYS untouched, benefits every LOS /
				// gunfire / pickup ray against characters.
				thread_local static wi::vector<XMFLOAT3> gg_skin_memo_pos;
				thread_local static wi::vector<uint32_t> gg_skin_memo_gen;
				thread_local static uint32_t gg_skin_memo_generation = 0;
				const bool gg_skinned_candidate =
					(softbody != nullptr && !softbody->boneData.empty()) ||
					(armature != nullptr && !armature->boneData.empty());
				if (gg_skinned_candidate)
				{
					const size_t vcount = mesh->vertex_positions.size();
					if (gg_skin_memo_gen.size() < vcount)
					{
						gg_skin_memo_gen.resize(vcount, 0u);
						gg_skin_memo_pos.resize(vcount);
					}
					if (++gg_skin_memo_generation == 0u) // wrap: invalidate everything once per 4G candidates
					{
						std::fill(gg_skin_memo_gen.begin(), gg_skin_memo_gen.end(), 0u);
						gg_skin_memo_generation = 1u;
					}
				}
				auto gg_skin_vertex_memo = [&](uint32_t i) -> XMVECTOR
				{
					if (gg_skin_memo_gen[i] == gg_skin_memo_generation)
						return XMLoadFloat3(&gg_skin_memo_pos[i]);
					const XMVECTOR p = (softbody != nullptr && !softbody->boneData.empty())
						? SkinVertex(*mesh, *softbody, i)
						: SkinVertex(*mesh, *armature, i);
					XMStoreFloat3(&gg_skin_memo_pos[i], p);
					gg_skin_memo_gen[i] = gg_skin_memo_generation;
					return p;
				};

				auto intersect_triangle = [&](uint32_t subsetIndex, uint32_t indexOffset, uint32_t triangleIndex)
				{
					gg_dbg_isect_tris.fetch_add(1, std::memory_order_relaxed);
					const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
					const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
					const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

					XMVECTOR p0;
					XMVECTOR p1;
					XMVECTOR p2;
					if (gg_skinned_candidate)
					{
						if (armature != nullptr && !armature->boneData.empty())
							gg_dbg_isect_skintris.fetch_add(1, std::memory_order_relaxed);
						p0 = gg_skin_vertex_memo(i0);
						p1 = gg_skin_vertex_memo(i1);
						p2 = gg_skin_vertex_memo(i2);
					}
					else
					{
						p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
						p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
						p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
					}

					float distance;
					XMFLOAT2 bary;
					if (wi::math::RayTriangleIntersects(rayOrigin_local, rayDirection_local, p0, p1, p2, distance, bary))
					{
						const XMVECTOR pos_local = XMVectorAdd(rayOrigin_local, rayDirection_local * distance);
						const XMVECTOR pos = XMVector3Transform(pos_local, objectMat);
						distance = wi::math::Distance(pos, rayOrigin);

						// Note: we do the TMin, Tmax check here, in world space! We use the RayTriangleIntersects in local space, so we don't use those in there
						if (distance < result.distance && distance >= ray.TMin && distance <= ray.TMax)
						{
							XMVECTOR nor;
							if (softbody != nullptr || mesh->vertex_normals.empty()) // Note: for soft body we compute it instead of loading the simulated normals
							{
								nor = XMVector3Cross(p2 - p1, p1 - p0);
							}
							else
							{
								nor = XMVectorBaryCentric(
									XMLoadFloat3(&mesh->vertex_normals[i0]),
									XMLoadFloat3(&mesh->vertex_normals[i1]),
									XMLoadFloat3(&mesh->vertex_normals[i2]),
									bary.x,
									bary.y
								);
							}
							nor = XMVector3Normalize(XMVector3TransformNormal(nor, objectMat));
							const XMVECTOR vel = pos - XMVector3Transform(pos_local, objectMatPrev);

							result.uv = {};
							if (!mesh->vertex_uvset_0.empty())
							{
								XMVECTOR uv = XMVectorBaryCentric(
									XMLoadFloat2(&mesh->vertex_uvset_0[i0]),
									XMLoadFloat2(&mesh->vertex_uvset_0[i1]),
									XMLoadFloat2(&mesh->vertex_uvset_0[i2]),
									bary.x,
									bary.y
								);
								result.uv.x = XMVectorGetX(uv);
								result.uv.y = XMVectorGetY(uv);
							}
							if (!mesh->vertex_uvset_1.empty())
							{
								XMVECTOR uv = XMVectorBaryCentric(
									XMLoadFloat2(&mesh->vertex_uvset_1[i0]),
									XMLoadFloat2(&mesh->vertex_uvset_1[i1]),
									XMLoadFloat2(&mesh->vertex_uvset_1[i2]),
									bary.x,
									bary.y
								);
								result.uv.z = XMVectorGetX(uv);
								result.uv.w = XMVectorGetY(uv);
							}

							result.entity = entity;
							XMStoreFloat3(&result.position, pos);
							XMStoreFloat3(&result.normal, nor);
							XMStoreFloat3(&result.velocity, vel);
							result.distance = distance;
							result.subsetIndex = (int)subsetIndex;
							result.vertexID0 = (int)i0;
							result.vertexID1 = (int)i1;
							result.vertexID2 = (int)i2;
							result.bary = bary;
						}
					}
				};

				// GGMAX 3.159 (BR-0009 m2): terrain chunks walk their LOD0 grid (gg_TerrainGridWalk) - every other mesh: stock
				GGTerrainGrid gg_grid;
				const bool gg_isgrid = gg_GetTerrainGrid(object, *mesh, matrix_objects[objectIndex], gg_grid);
				const bool gg_usebvh = mesh->bvh.IsValid() && !(gg_isgrid && gg_terrain_pick_mode != 0);
				const bool gg_usewalk = gg_isgrid && !gg_usebvh && gg_terrain_pick_mode != 2;
				if (gg_usebvh)
				{
					Ray ray_local = Ray(rayOrigin_local, rayDirection_local);

					mesh->bvh.Intersects(ray_local, 0, [&](uint32_t index) {
						const AABB& leaf = mesh->bvh_leaf_aabbs[index];
						const uint32_t triangleIndex = leaf.layerMask;
						const uint32_t subsetIndex = leaf.userdata;
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							return;
						const uint32_t indexOffset = subset.indexOffset;
						intersect_triangle(subsetIndex, indexOffset, triangleIndex);
					});
				}
				else if (gg_usewalk)
				{
					XMFLOAT3 gg_o, gg_d;
					XMStoreFloat3(&gg_o, rayOrigin_local);
					XMStoreFloat3(&gg_d, rayDirection_local);
					const uint32_t gg_off = gg_grid.indexOffset;
					gg_dbg_isect_gridwalks.fetch_add(1, std::memory_order_relaxed);
					gg_TerrainGridWalk(gg_grid, gg_o, gg_d, ray.TMax,
						[&](uint32_t tri) { intersect_triangle(0, gg_off, tri); intersect_triangle(0, gg_off, tri + 1); return false; },
						[&](float tSafe) { return result.distance < tSafe; }); // nothing in this or a later column can be closer
				}
				else
				{
					// Brute-force intersection test:
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh->GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							continue;
						const uint32_t indexOffset = subset.indexOffset;
						const uint32_t triangleCount = subset.indexCount / 3;

						for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
						{
							intersect_triangle(subsetIndex, indexOffset, triangleIndex);
						}
					}
				}

			}
		}

		if (filterMask & FILTER_RAGDOLL)
		{
			for (size_t i = 0; i < humanoids.GetCount(); ++i)
			{
				Entity entity = humanoids.GetEntity(i);
				const LayerComponent* layer = layers.GetComponent(entity);
				if (layer != nullptr && (layer->GetLayerMask() & layerMask) == 0)
					continue;

				const HumanoidComponent& humanoid = humanoids[i];
				if (humanoid.IsIntersectionDisabled())
					continue;
				if (!humanoid.ragdoll_bounds.intersects(ray))
					continue;

				for (auto& bp : humanoid.ragdoll_bodyparts)
				{
					float dist = 0;
					XMFLOAT3 direction = {};
					if (ray.intersects(bp.capsule, dist, direction) && dist < result.distance)
					{
						result.distance = dist;
						result.bary = {};
						result.entity = entity;
						result.humanoid_bone = bp.bone;
						result.normal = direction;
						result.uv = {};
						result.velocity = {};
						XMStoreFloat3(&result.position, rayOrigin + rayDirection * dist);
						result.subsetIndex = -1;
						result.vertexID0 = 0;
						result.vertexID1 = 0;
						result.vertexID2 = 0;
					}
				}
			}
		}

		result.orientation = ray.GetPlacementOrientation(result.position, result.normal);

		return result;
	}
	void Scene::IntersectsAll(wi::vector<RayIntersectionResult>& results, const Ray& ray, uint32_t filterMask, uint32_t layerMask, uint32_t lod) const
	{
		const XMVECTOR rayOrigin = XMLoadFloat3(&ray.origin);
		const XMVECTOR rayDirection = XMVector3Normalize(XMLoadFloat3(&ray.direction));

		if ((filterMask & FILTER_COLLIDER) && collider_bvh.IsValid())
		{
			collider_bvh.Intersects(ray, 0, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				if ((collider.layerMask & layerMask) == 0)
					return;

				float dist = 0;
				XMFLOAT3 direction = {};
				bool intersects = false;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					intersects = ray.intersects(collider.sphere, dist, direction);
					break;
				case ColliderComponent::Shape::Capsule:
					intersects = ray.intersects(collider.capsule, dist, direction);
					break;
				case ColliderComponent::Shape::Plane:
					intersects = ray.intersects(collider.plane, dist, direction);
					break;
				}

				if (intersects)
				{
					RayIntersectionResult result;
					result.distance = dist;
					result.bary = {};
					result.entity = colliders.GetEntity(collider_index);
					result.normal = direction;
					result.uv = {};
					result.velocity = {};
					XMStoreFloat3(&result.position, rayOrigin + rayDirection * dist);
					result.subsetIndex = -1;
					result.vertexID0 = 0;
					result.vertexID1 = 0;
					result.vertexID2 = 0;
					result.orientation = ray.GetPlacementOrientation(result.position, result.normal);
					results.push_back(result);
				}
			});
		}

		if (filterMask & FILTER_OBJECT_ALL)
		{
			const size_t objectCount = std::min(objects.GetCount(), aabb_objects.size());
			for (size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
			{
				const AABB& aabb = aabb_objects[objectIndex];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				if (!ray.intersects(aabb))
					continue;

				const ObjectComponent& object = objects[objectIndex];
				if (object.meshID == INVALID_ENTITY)
					continue;
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;

				const MeshComponent* mesh = meshes.GetComponent(object.meshID);
				if (mesh == nullptr)
					continue;

				const Entity entity = objects.GetEntity(objectIndex);
				const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
				const XMMATRIX objectMatPrev = XMLoadFloat4x4(&matrix_objects_prev[objectIndex]);
				const XMMATRIX objectMat_Inverse = XMMatrixInverse(nullptr, objectMat);
				const XMVECTOR rayOrigin_local = XMVector3Transform(rayOrigin, objectMat_Inverse);
				const XMVECTOR rayDirection_local = XMVector3Normalize(XMVector3TransformNormal(rayDirection, objectMat_Inverse));
				const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;

				auto intersect_triangle = [&](uint32_t subsetIndex, uint32_t indexOffset, uint32_t triangleIndex)
				{
					const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
					const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
					const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

					XMVECTOR p0;
					XMVECTOR p1;
					XMVECTOR p2;
					if (softbody != nullptr && !softbody->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *softbody, i0);
						p1 = SkinVertex(*mesh, *softbody, i1);
						p2 = SkinVertex(*mesh, *softbody, i2);
					}
					else if (armature != nullptr && !armature->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *armature, i0);
						p1 = SkinVertex(*mesh, *armature, i1);
						p2 = SkinVertex(*mesh, *armature, i2);
					}
					else
					{
						p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
						p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
						p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
					}

					float distance;
					XMFLOAT2 bary;
					if (wi::math::RayTriangleIntersects(rayOrigin_local, rayDirection_local, p0, p1, p2, distance, bary))
					{
						const XMVECTOR pos_local = XMVectorAdd(rayOrigin_local, rayDirection_local * distance);
						const XMVECTOR pos = XMVector3Transform(pos_local, objectMat);
						distance = wi::math::Distance(pos, rayOrigin);

						// Note: we do the TMin, Tmax check here, in world space! We use the RayTriangleIntersects in local space, so we don't use those in there
						if (distance >= ray.TMin && distance <= ray.TMax)
						{
							XMVECTOR nor;
							if (softbody != nullptr || mesh->vertex_normals.empty()) // Note: for soft body we compute it instead of loading the simulated normals
							{
								nor = XMVector3Cross(p2 - p1, p1 - p0);
							}
							else
							{
								nor = XMVectorBaryCentric(
									XMLoadFloat3(&mesh->vertex_normals[i0]),
									XMLoadFloat3(&mesh->vertex_normals[i1]),
									XMLoadFloat3(&mesh->vertex_normals[i2]),
									bary.x,
									bary.y
								);
							}
							nor = XMVector3Normalize(XMVector3TransformNormal(nor, objectMat));
							const XMVECTOR vel = pos - XMVector3Transform(pos_local, objectMatPrev);

							RayIntersectionResult result;
							if (!mesh->vertex_uvset_0.empty())
							{
								XMVECTOR uv = XMVectorBaryCentric(
									XMLoadFloat2(&mesh->vertex_uvset_0[i0]),
									XMLoadFloat2(&mesh->vertex_uvset_0[i1]),
									XMLoadFloat2(&mesh->vertex_uvset_0[i2]),
									bary.x,
									bary.y
								);
								result.uv.x = XMVectorGetX(uv);
								result.uv.y = XMVectorGetY(uv);
							}
							if (!mesh->vertex_uvset_1.empty())
							{
								XMVECTOR uv = XMVectorBaryCentric(
									XMLoadFloat2(&mesh->vertex_uvset_1[i0]),
									XMLoadFloat2(&mesh->vertex_uvset_1[i1]),
									XMLoadFloat2(&mesh->vertex_uvset_1[i2]),
									bary.x,
									bary.y
								);
								result.uv.z = XMVectorGetX(uv);
								result.uv.w = XMVectorGetY(uv);
							}

							result.entity = entity;
							XMStoreFloat3(&result.position, pos);
							XMStoreFloat3(&result.normal, nor);
							XMStoreFloat3(&result.velocity, vel);
							result.distance = distance;
							result.subsetIndex = (int)subsetIndex;
							result.vertexID0 = (int)i0;
							result.vertexID1 = (int)i1;
							result.vertexID2 = (int)i2;
							result.bary = bary;
							result.orientation = ray.GetPlacementOrientation(result.position, result.normal);
							results.push_back(result);
						}
					}
				};

				// GGMAX 3.159 (BR-0009 m2): terrain chunks walk their LOD0 grid (gg_TerrainGridWalk) - every other mesh: stock
				GGTerrainGrid gg_grid;
				const bool gg_isgrid = gg_GetTerrainGrid(object, *mesh, matrix_objects[objectIndex], gg_grid);
				const bool gg_usebvh = mesh->bvh.IsValid() && !(gg_isgrid && gg_terrain_pick_mode != 0);
				const bool gg_usewalk = gg_isgrid && !gg_usebvh && gg_terrain_pick_mode != 2;
				if (gg_usebvh)
				{
					Ray ray_local = Ray(rayOrigin_local, rayDirection_local);

					mesh->bvh.Intersects(ray_local, 0, [&](uint32_t index) {
						const AABB& leaf = mesh->bvh_leaf_aabbs[index];
						const uint32_t triangleIndex = leaf.layerMask;
						const uint32_t subsetIndex = leaf.userdata;
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							return;
						const uint32_t indexOffset = subset.indexOffset;
						intersect_triangle(subsetIndex, indexOffset, triangleIndex);
						});
				}
				else if (gg_usewalk)
				{
					XMFLOAT3 gg_o, gg_d;
					XMStoreFloat3(&gg_o, rayOrigin_local);
					XMStoreFloat3(&gg_d, rayDirection_local);
					const uint32_t gg_off = gg_grid.indexOffset;
					gg_dbg_isect_gridwalks.fetch_add(1, std::memory_order_relaxed);
					gg_TerrainGridWalk(gg_grid, gg_o, gg_d, ray.TMax,
						[&](uint32_t tri) { intersect_triangle(0, gg_off, tri); intersect_triangle(0, gg_off, tri + 1); return false; },
						[&](float) { return false; });
				}
				else
				{
					// Brute-force intersection test:
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh->GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							continue;
						const uint32_t indexOffset = subset.indexOffset;
						const uint32_t triangleCount = subset.indexCount / 3;

						for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
						{
							intersect_triangle(subsetIndex, indexOffset, triangleIndex);
						}
					}
				}

			}
		}

		if (filterMask & FILTER_RAGDOLL)
		{
			for (size_t i = 0; i < humanoids.GetCount(); ++i)
			{
				Entity entity = humanoids.GetEntity(i);
				const LayerComponent* layer = layers.GetComponent(entity);
				if (layer != nullptr && (layer->GetLayerMask() & layerMask) == 0)
					continue;

				const HumanoidComponent& humanoid = humanoids[i];
				if (humanoid.IsIntersectionDisabled())
					continue;
				if (!humanoid.ragdoll_bounds.intersects(ray))
					continue;

				for (auto& bp : humanoid.ragdoll_bodyparts)
				{
					float dist = 0;
					XMFLOAT3 direction = {};
					if (ray.intersects(bp.capsule, dist, direction))
					{
						RayIntersectionResult result;
						result.distance = dist;
						result.bary = {};
						result.entity = entity;
						result.humanoid_bone = bp.bone;
						result.normal = direction;
						result.uv = {};
						result.velocity = {};
						XMStoreFloat3(&result.position, rayOrigin + rayDirection * dist);
						result.subsetIndex = -1;
						result.vertexID0 = 0;
						result.vertexID1 = 0;
						result.vertexID2 = 0;
						result.orientation = ray.GetPlacementOrientation(result.position, result.normal);
						results.push_back(result);
					}
				}
			}
		}
	}
	bool Scene::IntersectsFirst(const Ray& ray, uint32_t filterMask, uint32_t layerMask, uint32_t lod) const
	{
		bool result = false;

		const XMVECTOR rayOrigin = XMLoadFloat3(&ray.origin);
		const XMVECTOR rayDirection = XMVector3Normalize(XMLoadFloat3(&ray.direction));

		if ((filterMask & FILTER_COLLIDER) && collider_bvh.IsValid())
		{
			collider_bvh.IntersectsFirst(ray, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return false;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				if ((collider.layerMask & layerMask) == 0)
					return false;

				float dist = 0;
				XMFLOAT3 direction = {};
				bool intersects = false;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					intersects = ray.intersects(collider.sphere, dist, direction);
					break;
				case ColliderComponent::Shape::Capsule:
					intersects = ray.intersects(collider.capsule, dist, direction);
					break;
				case ColliderComponent::Shape::Plane:
					intersects = ray.intersects(collider.plane, dist, direction);
					break;
				}

				if (intersects)
				{
					result = true;
					return true;
				}
				return false;
			});
			if (result)
				return result;
		}

		if (filterMask & FILTER_OBJECT_ALL)
		{
			const size_t objectCount = std::min(objects.GetCount(), aabb_objects.size());
			for (size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
			{
				const AABB& aabb = aabb_objects[objectIndex];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				if (!ray.intersects(aabb))
					continue;

				const ObjectComponent& object = objects[objectIndex];
				if (object.meshID == INVALID_ENTITY)
					continue;
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;

				const MeshComponent* mesh = meshes.GetComponent(object.meshID);
				if (mesh == nullptr)
					continue;

				const Entity entity = objects.GetEntity(objectIndex);
				const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
				const XMMATRIX objectMatPrev = XMLoadFloat4x4(&matrix_objects_prev[objectIndex]);
				const XMMATRIX objectMat_Inverse = XMMatrixInverse(nullptr, objectMat);
				const XMVECTOR rayOrigin_local = XMVector3Transform(rayOrigin, objectMat_Inverse);
				const XMVECTOR rayDirection_local = XMVector3Normalize(XMVector3TransformNormal(rayDirection, objectMat_Inverse));
				const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;

				auto intersect_triangle = [&](uint32_t subsetIndex, uint32_t indexOffset, uint32_t triangleIndex)
				{
					const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
					const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
					const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

					XMVECTOR p0;
					XMVECTOR p1;
					XMVECTOR p2;
					if (softbody != nullptr && !softbody->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *softbody, i0);
						p1 = SkinVertex(*mesh, *softbody, i1);
						p2 = SkinVertex(*mesh, *softbody, i2);
					}
					else if (armature != nullptr && !armature->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *armature, i0);
						p1 = SkinVertex(*mesh, *armature, i1);
						p2 = SkinVertex(*mesh, *armature, i2);
					}
					else
					{
						p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
						p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
						p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
					}

					float distance;
					XMFLOAT2 bary;
					if (wi::math::RayTriangleIntersects(rayOrigin_local, rayDirection_local, p0, p1, p2, distance, bary))
					{
						const XMVECTOR pos_local = XMVectorAdd(rayOrigin_local, rayDirection_local * distance);
						const XMVECTOR pos = XMVector3Transform(pos_local, objectMat);
						distance = wi::math::Distance(pos, rayOrigin);

						// Note: we do the TMin, Tmax check here, in world space! We use the RayTriangleIntersects in local space, so we don't use those in there
						if (distance >= ray.TMin && distance <= ray.TMax)
						{
							result = true;
							return true;
						}
					}
					return false;
				};

				// GGMAX 3.159 (BR-0009 m2): terrain chunks walk their LOD0 grid (gg_TerrainGridWalk) - every other mesh: stock
				GGTerrainGrid gg_grid;
				const bool gg_isgrid = gg_GetTerrainGrid(object, *mesh, matrix_objects[objectIndex], gg_grid);
				const bool gg_usebvh = mesh->bvh.IsValid() && !(gg_isgrid && gg_terrain_pick_mode != 0);
				const bool gg_usewalk = gg_isgrid && !gg_usebvh && gg_terrain_pick_mode != 2;
				if (gg_usebvh)
				{
					Ray ray_local = Ray(rayOrigin_local, rayDirection_local);

					mesh->bvh.IntersectsFirst(ray_local, [&](uint32_t index) {
						const AABB& leaf = mesh->bvh_leaf_aabbs[index];
						const uint32_t triangleIndex = leaf.layerMask;
						const uint32_t subsetIndex = leaf.userdata;
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							return false;
						const uint32_t indexOffset = subset.indexOffset;
						return intersect_triangle(subsetIndex, indexOffset, triangleIndex);
					});
				}
				else if (gg_usewalk)
				{
					XMFLOAT3 gg_o, gg_d;
					XMStoreFloat3(&gg_o, rayOrigin_local);
					XMStoreFloat3(&gg_d, rayDirection_local);
					const uint32_t gg_off = gg_grid.indexOffset;
					gg_dbg_isect_gridwalks.fetch_add(1, std::memory_order_relaxed);
					bool gg_hit = false;
					gg_TerrainGridWalk(gg_grid, gg_o, gg_d, ray.TMax,
						[&](uint32_t tri) { gg_hit = intersect_triangle(0, gg_off, tri) || intersect_triangle(0, gg_off, tri + 1); return gg_hit; },
						[&](float) { return false; });
					if (gg_hit)
					{
						result = true;
						return true;
					}
				}
				else
				{
					// Brute-force intersection test:
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh->GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							continue;
						const uint32_t indexOffset = subset.indexOffset;
						const uint32_t triangleCount = subset.indexCount / 3;

						for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
						{
							if (intersect_triangle(subsetIndex, indexOffset, triangleIndex))
							{
								result = true;
								return true;
							}
						}
					}
				}

			}
		}

		if (filterMask & FILTER_RAGDOLL)
		{
			for (size_t i = 0; i < humanoids.GetCount(); ++i)
			{
				Entity entity = humanoids.GetEntity(i);
				const LayerComponent* layer = layers.GetComponent(entity);
				if (layer != nullptr && (layer->GetLayerMask() & layerMask) == 0)
					continue;

				const HumanoidComponent& humanoid = humanoids[i];
				if (humanoid.IsIntersectionDisabled())
					continue;
				if (!humanoid.ragdoll_bounds.intersects(ray))
					continue;

				for (auto& bp : humanoid.ragdoll_bodyparts)
				{
					float dist = 0;
					XMFLOAT3 direction = {};
					if (ray.intersects(bp.capsule, dist, direction))
					{
						return true;
					}
				}
			}
		}

		return result;
	}

	Scene::SphereIntersectionResult Scene::Intersects(const Sphere& sphere, uint32_t filterMask, uint32_t layerMask, uint32_t lod) const
	{
		SphereIntersectionResult result;

		const XMVECTOR Center = XMLoadFloat3(&sphere.center);
		const XMVECTOR Radius = XMVectorReplicate(sphere.radius);
		const XMVECTOR RadiusSq = XMVectorMultiply(Radius, Radius);

		if ((filterMask & FILTER_COLLIDER) && collider_bvh.IsValid())
		{
			collider_bvh.Intersects(sphere, 0, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				if ((collider.layerMask & layerMask) == 0)
					return;

				float dist = 0;
				XMFLOAT3 direction = {};
				XMFLOAT3 position = {};
				bool intersects = false;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					intersects = sphere.intersects(collider.sphere, dist, direction);
					XMStoreFloat3(&position, XMLoadFloat3(&collider.sphere.center) + XMLoadFloat3(&direction) * dist);
					break;
				case ColliderComponent::Shape::Capsule:
					intersects = sphere.intersects(collider.capsule, dist, direction);
					break;
				case ColliderComponent::Shape::Plane:
					intersects = sphere.intersects(collider.plane, dist, direction);
					break;
				}

				if (intersects)
				{
					if (dist > result.depth)
					{
						result.depth = dist;
						result.entity = colliders.GetEntity(collider_index);
						result.normal = direction;
						result.position = position;
						result.velocity = {};
					}
				}
			});
		}

		if (filterMask & FILTER_OBJECT_ALL)
		{
			const size_t objectCount = std::min(objects.GetCount(), aabb_objects.size());
			for (size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
			{
				const AABB& aabb = aabb_objects[objectIndex];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				if (!sphere.intersects(aabb))
					continue;

				const ObjectComponent& object = objects[objectIndex];
				if (object.meshID == INVALID_ENTITY)
					continue;
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;

				const MeshComponent* mesh = meshes.GetComponent(object.meshID);
				if (mesh == nullptr)
					continue;

				const Entity entity = objects.GetEntity(objectIndex);
				const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
				const XMMATRIX objectMatPrev = XMLoadFloat4x4(&matrix_objects_prev[objectIndex]);
				const XMMATRIX objectMatInverse = XMMatrixInverse(nullptr, objectMat);
				const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;

				auto intersect_triangle = [&](uint32_t subsetIndex, uint32_t indexOffset, uint32_t triangleIndex, bool doubleSided)
				{
					const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
					const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
					const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

					XMVECTOR p0;
					XMVECTOR p1;
					XMVECTOR p2;
					if (softbody != nullptr && !softbody->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *softbody, i0);
						p1 = SkinVertex(*mesh, *softbody, i1);
						p2 = SkinVertex(*mesh, *softbody, i2);
					}
					else if (armature != nullptr && !armature->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *armature, i0);
						p1 = SkinVertex(*mesh, *armature, i1);
						p2 = SkinVertex(*mesh, *armature, i2);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}
					else
					{
						p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
						p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
						p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}

					XMFLOAT3 min, max;
					XMStoreFloat3(&min, XMVectorMin(p0, XMVectorMin(p1, p2)));
					XMStoreFloat3(&max, XMVectorMax(p0, XMVectorMax(p1, p2)));
					AABB aabb_triangle(min, max);
					if (sphere.intersects(aabb_triangle) == AABB::OUTSIDE)
						return;

					// Compute the plane of the triangle (has to be normalized).
					XMVECTOR N = XMVector3Normalize(XMVector3Cross(p1 - p0, p2 - p0));

					// Assert that the triangle is not degenerate.
					assert(!XMVector3Equal(N, XMVectorZero()));

					// Find the nearest feature on the triangle to the sphere.
					XMVECTOR Dist = XMVector3Dot(XMVectorSubtract(Center, p0), N);

					if (!doubleSided && XMVectorGetX(Dist) > 0)
						return; // pass through back faces

					// If the center of the sphere is farther from the plane of the triangle than
					// the radius of the sphere, then there cannot be an intersection.
					XMVECTOR NoIntersection = XMVectorLess(Dist, XMVectorNegate(Radius));
					NoIntersection = XMVectorOrInt(NoIntersection, XMVectorGreater(Dist, Radius));

					// Project the center of the sphere onto the plane of the triangle.
					XMVECTOR Point0 = XMVectorNegativeMultiplySubtract(N, Dist, Center);

					// Is it inside all the edges? If so we intersect because the distance 
					// to the plane is less than the radius.
					//XMVECTOR Intersection = DirectX::Internal::PointOnPlaneInsideTriangle(Point0, p0, p1, p2);

					// Compute the cross products of the vector from the base of each edge to 
					// the point with each edge vector.
					XMVECTOR C0 = XMVector3Cross(XMVectorSubtract(Point0, p0), XMVectorSubtract(p1, p0));
					XMVECTOR C1 = XMVector3Cross(XMVectorSubtract(Point0, p1), XMVectorSubtract(p2, p1));
					XMVECTOR C2 = XMVector3Cross(XMVectorSubtract(Point0, p2), XMVectorSubtract(p0, p2));

					// If the cross product points in the same direction as the normal the the
					// point is inside the edge (it is zero if is on the edge).
					XMVECTOR Zero = XMVectorZero();
					XMVECTOR Inside0 = XMVectorLessOrEqual(XMVector3Dot(C0, N), Zero);
					XMVECTOR Inside1 = XMVectorLessOrEqual(XMVector3Dot(C1, N), Zero);
					XMVECTOR Inside2 = XMVectorLessOrEqual(XMVector3Dot(C2, N), Zero);

					// If the point inside all of the edges it is inside.
					XMVECTOR Intersection = XMVectorAndInt(XMVectorAndInt(Inside0, Inside1), Inside2);

					bool inside = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					// Find the nearest point on each edge.

					// Edge 0,1
					XMVECTOR Point1 = DirectX::Internal::PointOnLineSegmentNearestPoint(p0, p1, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point1)), RadiusSq));

					// Edge 1,2
					XMVECTOR Point2 = DirectX::Internal::PointOnLineSegmentNearestPoint(p1, p2, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point2)), RadiusSq));

					// Edge 2,0
					XMVECTOR Point3 = DirectX::Internal::PointOnLineSegmentNearestPoint(p2, p0, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point3)), RadiusSq));

					bool intersects = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					if (intersects)
					{
						XMVECTOR bestPoint = Point0;
						if (!inside)
						{
							// If the sphere center's projection on the triangle plane is not within the triangle,
							//	determine the closest point on triangle to the sphere center
							float bestDist = XMVectorGetX(XMVector3LengthSq(Point1 - Center));
							bestPoint = Point1;

							float d = XMVectorGetX(XMVector3LengthSq(Point2 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point2;
							}
							d = XMVectorGetX(XMVector3LengthSq(Point3 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point3;
							}
						}
						XMVECTOR intersectionVec = Center - bestPoint;
						XMVECTOR intersectionVecLen = XMVector3Length(intersectionVec);

						float depth = sphere.radius - XMVectorGetX(intersectionVecLen);
						if (depth > result.depth)
						{
							result.entity = entity;
							result.depth = depth;
							XMStoreFloat3(&result.position, bestPoint);
							XMStoreFloat3(&result.normal, intersectionVec / intersectionVecLen);

							XMVECTOR vel = bestPoint - XMVector3Transform(XMVector3Transform(bestPoint, objectMatInverse), objectMatPrev);
							XMStoreFloat3(&result.velocity, vel);

							result.subsetIndex = (int)subsetIndex;
						}
					}
				};

				if (mesh->bvh.IsValid())
				{
					XMFLOAT3 center_local;
					float radius_local;
					XMStoreFloat3(&center_local, XMVector3Transform(XMLoadFloat3(&sphere.center), objectMatInverse));
					XMStoreFloat(&radius_local, XMVector3Length(XMVector3TransformNormal(XMLoadFloat(&sphere.radius), objectMatInverse)));
					Sphere sphere_local = Sphere(center_local, radius_local);

					mesh->bvh.Intersects(sphere_local, 0, [&](uint32_t index) {
						const AABB& leaf = mesh->bvh_leaf_aabbs[index];
						const uint32_t triangleIndex = leaf.layerMask;
						const uint32_t subsetIndex = leaf.userdata;
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							return;
						const uint32_t indexOffset = subset.indexOffset;
						intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
					});
				}
				else
				{
					// Brute-force intersection test:
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh->GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							continue;
						const uint32_t indexOffset = subset.indexOffset;
						const uint32_t triangleCount = subset.indexCount / 3;
						for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
						{
							intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
						}
					}
				}

			}
		}

		if (filterMask & FILTER_RAGDOLL)
		{
			for (size_t i = 0; i < humanoids.GetCount(); ++i)
			{
				Entity entity = humanoids.GetEntity(i);
				const LayerComponent* layer = layers.GetComponent(entity);
				if (layer != nullptr && (layer->GetLayerMask() & layerMask) == 0)
					continue;

				const HumanoidComponent& humanoid = humanoids[i];
				if (humanoid.IsIntersectionDisabled())
					continue;
				if (!humanoid.ragdoll_bounds.intersects(sphere))
					continue;

				for (auto& bp : humanoid.ragdoll_bodyparts)
				{
					float dist = 0;
					XMFLOAT3 direction = {};
					if (sphere.intersects(bp.capsule, dist, direction) && dist > result.depth)
					{
						result.depth = dist;
						result.entity = entity;
						result.humanoid_bone = bp.bone;
						result.normal = direction;
						result.velocity = {};
						result.position = {};
						result.subsetIndex = -1;
					}
				}
			}
		}

		result.orientation = sphere.GetPlacementOrientation(result.position, result.normal);

		return result;
	}
	void Scene::IntersectsAll(wi::vector<SphereIntersectionResult>& results, const Sphere& sphere, uint32_t filterMask, uint32_t layerMask, uint32_t lod) const
	{
		const XMVECTOR Center = XMLoadFloat3(&sphere.center);
		const XMVECTOR Radius = XMVectorReplicate(sphere.radius);
		const XMVECTOR RadiusSq = XMVectorMultiply(Radius, Radius);

		if ((filterMask & FILTER_COLLIDER) && collider_bvh.IsValid())
		{
			collider_bvh.Intersects(sphere, 0, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				if ((collider.layerMask & layerMask) == 0)
					return;

				float dist = 0;
				XMFLOAT3 direction = {};
				XMFLOAT3 position = {};
				bool intersects = false;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					intersects = sphere.intersects(collider.sphere, dist, direction);
					XMStoreFloat3(&position, XMLoadFloat3(&collider.sphere.center) + XMLoadFloat3(&direction) * dist);
					break;
				case ColliderComponent::Shape::Capsule:
					intersects = sphere.intersects(collider.capsule, dist, direction);
					break;
				case ColliderComponent::Shape::Plane:
					intersects = sphere.intersects(collider.plane, dist, direction);
					break;
				}

				if (intersects)
				{
					SphereIntersectionResult result;
					result.depth = dist;
					result.entity = colliders.GetEntity(collider_index);
					result.normal = direction;
					result.position = position;
					result.velocity = {};
					result.orientation = sphere.GetPlacementOrientation(result.position, result.normal);
					results.push_back(result);
				}
			});
		}

		if (filterMask & FILTER_OBJECT_ALL)
		{
			const size_t objectCount = std::min(objects.GetCount(), aabb_objects.size());
			for (size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
			{
				const AABB& aabb = aabb_objects[objectIndex];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				if (!sphere.intersects(aabb))
					continue;

				const ObjectComponent& object = objects[objectIndex];
				if (object.meshID == INVALID_ENTITY)
					continue;
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;

				const MeshComponent* mesh = meshes.GetComponent(object.meshID);
				if (mesh == nullptr)
					continue;

				const Entity entity = objects.GetEntity(objectIndex);
				const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
				const XMMATRIX objectMatPrev = XMLoadFloat4x4(&matrix_objects_prev[objectIndex]);
				const XMMATRIX objectMatInverse = XMMatrixInverse(nullptr, objectMat);
				const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;

				auto intersect_triangle = [&](uint32_t subsetIndex, uint32_t indexOffset, uint32_t triangleIndex, bool doubleSided)
				{
					const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
					const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
					const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

					XMVECTOR p0;
					XMVECTOR p1;
					XMVECTOR p2;
					if (softbody != nullptr && !softbody->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *softbody, i0);
						p1 = SkinVertex(*mesh, *softbody, i1);
						p2 = SkinVertex(*mesh, *softbody, i2);
					}
					else if (armature != nullptr && !armature->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *armature, i0);
						p1 = SkinVertex(*mesh, *armature, i1);
						p2 = SkinVertex(*mesh, *armature, i2);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}
					else
					{
						p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
						p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
						p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}

					XMFLOAT3 min, max;
					XMStoreFloat3(&min, XMVectorMin(p0, XMVectorMin(p1, p2)));
					XMStoreFloat3(&max, XMVectorMax(p0, XMVectorMax(p1, p2)));
					AABB aabb_triangle(min, max);
					if (sphere.intersects(aabb_triangle) == AABB::OUTSIDE)
						return;

					// Compute the plane of the triangle (has to be normalized).
					XMVECTOR N = XMVector3Normalize(XMVector3Cross(p1 - p0, p2 - p0));

					// Assert that the triangle is not degenerate.
					assert(!XMVector3Equal(N, XMVectorZero()));

					// Find the nearest feature on the triangle to the sphere.
					XMVECTOR Dist = XMVector3Dot(XMVectorSubtract(Center, p0), N);

					if (!doubleSided && XMVectorGetX(Dist) > 0)
						return; // pass through back faces

					// If the center of the sphere is farther from the plane of the triangle than
					// the radius of the sphere, then there cannot be an intersection.
					XMVECTOR NoIntersection = XMVectorLess(Dist, XMVectorNegate(Radius));
					NoIntersection = XMVectorOrInt(NoIntersection, XMVectorGreater(Dist, Radius));

					// Project the center of the sphere onto the plane of the triangle.
					XMVECTOR Point0 = XMVectorNegativeMultiplySubtract(N, Dist, Center);

					// Is it inside all the edges? If so we intersect because the distance 
					// to the plane is less than the radius.
					//XMVECTOR Intersection = DirectX::Internal::PointOnPlaneInsideTriangle(Point0, p0, p1, p2);

					// Compute the cross products of the vector from the base of each edge to 
					// the point with each edge vector.
					XMVECTOR C0 = XMVector3Cross(XMVectorSubtract(Point0, p0), XMVectorSubtract(p1, p0));
					XMVECTOR C1 = XMVector3Cross(XMVectorSubtract(Point0, p1), XMVectorSubtract(p2, p1));
					XMVECTOR C2 = XMVector3Cross(XMVectorSubtract(Point0, p2), XMVectorSubtract(p0, p2));

					// If the cross product points in the same direction as the normal the the
					// point is inside the edge (it is zero if is on the edge).
					XMVECTOR Zero = XMVectorZero();
					XMVECTOR Inside0 = XMVectorLessOrEqual(XMVector3Dot(C0, N), Zero);
					XMVECTOR Inside1 = XMVectorLessOrEqual(XMVector3Dot(C1, N), Zero);
					XMVECTOR Inside2 = XMVectorLessOrEqual(XMVector3Dot(C2, N), Zero);

					// If the point inside all of the edges it is inside.
					XMVECTOR Intersection = XMVectorAndInt(XMVectorAndInt(Inside0, Inside1), Inside2);

					bool inside = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					// Find the nearest point on each edge.

					// Edge 0,1
					XMVECTOR Point1 = DirectX::Internal::PointOnLineSegmentNearestPoint(p0, p1, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point1)), RadiusSq));

					// Edge 1,2
					XMVECTOR Point2 = DirectX::Internal::PointOnLineSegmentNearestPoint(p1, p2, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point2)), RadiusSq));

					// Edge 2,0
					XMVECTOR Point3 = DirectX::Internal::PointOnLineSegmentNearestPoint(p2, p0, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point3)), RadiusSq));

					bool intersects = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					if (intersects)
					{
						XMVECTOR bestPoint = Point0;
						if (!inside)
						{
							// If the sphere center's projection on the triangle plane is not within the triangle,
							//	determine the closest point on triangle to the sphere center
							float bestDist = XMVectorGetX(XMVector3LengthSq(Point1 - Center));
							bestPoint = Point1;

							float d = XMVectorGetX(XMVector3LengthSq(Point2 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point2;
							}
							d = XMVectorGetX(XMVector3LengthSq(Point3 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point3;
							}
						}
						XMVECTOR intersectionVec = Center - bestPoint;
						XMVECTOR intersectionVecLen = XMVector3Length(intersectionVec);

						float depth = sphere.radius - XMVectorGetX(intersectionVecLen);

						{
							SphereIntersectionResult result;
							result.entity = entity;
							result.depth = depth;
							XMStoreFloat3(&result.position, bestPoint);
							XMStoreFloat3(&result.normal, intersectionVec / intersectionVecLen);

							XMVECTOR vel = bestPoint - XMVector3Transform(XMVector3Transform(bestPoint, objectMatInverse), objectMatPrev);
							XMStoreFloat3(&result.velocity, vel);

							result.subsetIndex = (int)subsetIndex;
							result.orientation = sphere.GetPlacementOrientation(result.position, result.normal);
							results.push_back(result);
						}
					}
				};

				if (mesh->bvh.IsValid())
				{
					XMFLOAT3 center_local;
					float radius_local;
					XMStoreFloat3(&center_local, XMVector3Transform(XMLoadFloat3(&sphere.center), objectMatInverse));
					XMStoreFloat(&radius_local, XMVector3Length(XMVector3TransformNormal(XMLoadFloat(&sphere.radius), objectMatInverse)));
					Sphere sphere_local = Sphere(center_local, radius_local);

					mesh->bvh.Intersects(sphere_local, 0, [&](uint32_t index) {
						const AABB& leaf = mesh->bvh_leaf_aabbs[index];
						const uint32_t triangleIndex = leaf.layerMask;
						const uint32_t subsetIndex = leaf.userdata;
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							return;
						const uint32_t indexOffset = subset.indexOffset;
						intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
					});
				}
				else
				{
					// Brute-force intersection test:
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh->GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							continue;
						const uint32_t indexOffset = subset.indexOffset;
						const uint32_t triangleCount = subset.indexCount / 3;
						for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
						{
							intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
						}
					}
				}

			}
		}

		if (filterMask & FILTER_RAGDOLL)
		{
			for (size_t i = 0; i < humanoids.GetCount(); ++i)
			{
				Entity entity = humanoids.GetEntity(i);
				const LayerComponent* layer = layers.GetComponent(entity);
				if (layer != nullptr && (layer->GetLayerMask() & layerMask) == 0)
					continue;

				const HumanoidComponent& humanoid = humanoids[i];
				if (humanoid.IsIntersectionDisabled())
					continue;
				if (!humanoid.ragdoll_bounds.intersects(sphere))
					continue;

				for (auto& bp : humanoid.ragdoll_bodyparts)
				{
					float dist = 0;
					XMFLOAT3 direction = {};
					if (sphere.intersects(bp.capsule, dist, direction))
					{
						SphereIntersectionResult result;
						result.depth = dist;
						result.entity = entity;
						result.humanoid_bone = bp.bone;
						result.normal = direction;
						result.velocity = {};
						result.position = {};
						result.subsetIndex = -1;
						result.orientation = sphere.GetPlacementOrientation(result.position, result.normal);
						results.push_back(result);
					}
				}
			}
		}
	}

	Scene::CapsuleIntersectionResult Scene::Intersects(const Capsule& capsule, uint32_t filterMask, uint32_t layerMask, uint32_t lod) const
	{
		CapsuleIntersectionResult result;

		const XMVECTOR Base = XMLoadFloat3(&capsule.base);
		const XMVECTOR Tip = XMLoadFloat3(&capsule.tip);
		const XMVECTOR Radius = XMVectorReplicate(capsule.radius);
		const XMVECTOR Axis = XMVector3Normalize(Tip - Base);
		const XMVECTOR LineEndOffset = Axis * Radius;
		const XMVECTOR A = Base + LineEndOffset;
		const XMVECTOR B = Tip - LineEndOffset;
		const XMVECTOR RadiusSq = XMVectorMultiply(Radius, Radius);
		const AABB capsule_aabb = capsule.getAABB();

		if ((filterMask & FILTER_COLLIDER) && collider_bvh.IsValid())
		{
			collider_bvh.Intersects(capsule_aabb, 0, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				if ((collider.layerMask & layerMask) == 0)
					return;

				float dist = 0;
				XMFLOAT3 direction = {};
				XMFLOAT3 position = {};
				bool intersects = false;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					intersects = capsule.intersects(collider.sphere, dist, direction);
					XMStoreFloat3(&position, XMLoadFloat3(&collider.sphere.center) + XMLoadFloat3(&direction) * dist);
					break;
				case ColliderComponent::Shape::Capsule:
					intersects = capsule.intersects(collider.capsule, position, direction, dist);
					break;
				case ColliderComponent::Shape::Plane:
					intersects = capsule.intersects(collider.plane, dist, direction);
					break;
				}

				if (intersects)
				{
					if (dist > result.depth)
					{
						result.depth = dist;
						result.entity = colliders.GetEntity(collider_index);
						result.normal = direction;
						result.position = position;
						result.velocity = {};
					}
				}
			});
		}

		if (filterMask & FILTER_OBJECT_ALL)
		{
			const size_t objectCount = std::min(objects.GetCount(), aabb_objects.size());
			for (size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
			{
				const AABB& aabb = aabb_objects[objectIndex];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				if (capsule_aabb.intersects(aabb) == AABB::INTERSECTION_TYPE::OUTSIDE)
					continue;

				const ObjectComponent& object = objects[objectIndex];

				if (object.meshID == INVALID_ENTITY)
					continue;
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;

				const MeshComponent* mesh = meshes.GetComponent(object.meshID);
				if (mesh == nullptr)
					continue;

				const Entity entity = objects.GetEntity(objectIndex);
				const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
				const XMMATRIX objectMatPrev = XMLoadFloat4x4(&matrix_objects_prev[objectIndex]);
				const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;
				const XMMATRIX objectMat_Inverse = XMMatrixInverse(nullptr, objectMat);
				
				auto intersect_triangle = [&](uint32_t subsetIndex, uint32_t indexOffset, uint32_t triangleIndex, bool doubleSided)
				{
					const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
					const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
					const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

					XMVECTOR p0;
					XMVECTOR p1;
					XMVECTOR p2;
					if (softbody != nullptr && !softbody->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *softbody, i0);
						p1 = SkinVertex(*mesh, *softbody, i1);
						p2 = SkinVertex(*mesh, *softbody, i2);
					}
					else if (armature != nullptr && !armature->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *armature, i0);
						p1 = SkinVertex(*mesh, *armature, i1);
						p2 = SkinVertex(*mesh, *armature, i2);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}
					else
					{
						p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
						p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
						p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}

					XMFLOAT3 min, max;
					XMStoreFloat3(&min, XMVectorMin(p0, XMVectorMin(p1, p2)));
					XMStoreFloat3(&max, XMVectorMax(p0, XMVectorMax(p1, p2)));
					AABB aabb_triangle(min, max);
					if (capsule_aabb.intersects(aabb_triangle) == AABB::OUTSIDE)
						return;

					// Compute the plane of the triangle (has to be normalized).
					XMVECTOR N = XMVector3Normalize(XMVector3Cross(p1 - p0, p2 - p0));

					XMVECTOR ReferencePoint;
					XMVECTOR d = XMVector3Normalize(B - A);
					if (std::abs(XMVectorGetX(XMVector3Dot(N, d))) < FLT_EPSILON)
					{
						// Capsule line cannot be intersected with triangle plane (they are parallel)
						//	In this case, just take a point from triangle
						ReferencePoint = p0;
					}
					else
					{
						// Intersect capsule line with triangle plane:
						XMVECTOR t = XMVector3Dot(N, (Base - p0) / XMVectorAbs(XMVector3Dot(N, d)));
						XMVECTOR LinePlaneIntersection = Base + d * t;

						// Compute the cross products of the vector from the base of each edge to 
						// the point with each edge vector.
						XMVECTOR C0 = XMVector3Cross(XMVectorSubtract(LinePlaneIntersection, p0), XMVectorSubtract(p1, p0));
						XMVECTOR C1 = XMVector3Cross(XMVectorSubtract(LinePlaneIntersection, p1), XMVectorSubtract(p2, p1));
						XMVECTOR C2 = XMVector3Cross(XMVectorSubtract(LinePlaneIntersection, p2), XMVectorSubtract(p0, p2));

						// If the cross product points in the same direction as the normal the the
						// point is inside the edge (it is zero if is on the edge).
						XMVECTOR Zero = XMVectorZero();
						XMVECTOR Inside0 = XMVectorLessOrEqual(XMVector3Dot(C0, N), Zero);
						XMVECTOR Inside1 = XMVectorLessOrEqual(XMVector3Dot(C1, N), Zero);
						XMVECTOR Inside2 = XMVectorLessOrEqual(XMVector3Dot(C2, N), Zero);

						// If the point inside all of the edges it is inside.
						XMVECTOR Intersection = XMVectorAndInt(XMVectorAndInt(Inside0, Inside1), Inside2);

						bool inside = XMVectorGetIntX(Intersection) != 0;

						if (inside)
						{
							ReferencePoint = LinePlaneIntersection;
						}
						else
						{
							// Find the nearest point on each edge.

							// Edge 0,1
							XMVECTOR Point1 = wi::math::ClosestPointOnLineSegment(p0, p1, LinePlaneIntersection);

							// Edge 1,2
							XMVECTOR Point2 = wi::math::ClosestPointOnLineSegment(p1, p2, LinePlaneIntersection);

							// Edge 2,0
							XMVECTOR Point3 = wi::math::ClosestPointOnLineSegment(p2, p0, LinePlaneIntersection);

							ReferencePoint = Point1;
							float bestDist = XMVectorGetX(XMVector3LengthSq(Point1 - LinePlaneIntersection));
							float d = abs(XMVectorGetX(XMVector3LengthSq(Point2 - LinePlaneIntersection)));
							if (d < bestDist)
							{
								bestDist = d;
								ReferencePoint = Point2;
							}
							d = abs(XMVectorGetX(XMVector3LengthSq(Point3 - LinePlaneIntersection)));
							if (d < bestDist)
							{
								bestDist = d;
								ReferencePoint = Point3;
							}
						}


					}

					// Place a sphere on closest point on line segment to intersection:
					XMVECTOR Center = wi::math::ClosestPointOnLineSegment(A, B, ReferencePoint);

					// Assert that the triangle is not degenerate.
					assert(!XMVector3Equal(N, XMVectorZero()));

					// Find the nearest feature on the triangle to the sphere.
					XMVECTOR Dist = XMVector3Dot(XMVectorSubtract(Center, p0), N);

					bool onBackside = XMVectorGetX(Dist) > 0;
					if (!doubleSided && onBackside)
						return; // pass through back faces

					// If the center of the sphere is farther from the plane of the triangle than
					// the radius of the sphere, then there cannot be an intersection.
					XMVECTOR NoIntersection = XMVectorLess(Dist, XMVectorNegate(Radius));
					NoIntersection = XMVectorOrInt(NoIntersection, XMVectorGreater(Dist, Radius));

					// Project the center of the sphere onto the plane of the triangle.
					XMVECTOR Point0 = XMVectorNegativeMultiplySubtract(N, Dist, Center);

					// Is it inside all the edges? If so we intersect because the distance 
					// to the plane is less than the radius.
					//XMVECTOR Intersection = DirectX::Internal::PointOnPlaneInsideTriangle(Point0, p0, p1, p2);

					// Compute the cross products of the vector from the base of each edge to 
					// the point with each edge vector.
					XMVECTOR C0 = XMVector3Cross(XMVectorSubtract(Point0, p0), XMVectorSubtract(p1, p0));
					XMVECTOR C1 = XMVector3Cross(XMVectorSubtract(Point0, p1), XMVectorSubtract(p2, p1));
					XMVECTOR C2 = XMVector3Cross(XMVectorSubtract(Point0, p2), XMVectorSubtract(p0, p2));

					// If the cross product points in the same direction as the normal the the
					// point is inside the edge (it is zero if is on the edge).
					XMVECTOR Zero = XMVectorZero();
					XMVECTOR Inside0 = XMVectorLessOrEqual(XMVector3Dot(C0, N), Zero);
					XMVECTOR Inside1 = XMVectorLessOrEqual(XMVector3Dot(C1, N), Zero);
					XMVECTOR Inside2 = XMVectorLessOrEqual(XMVector3Dot(C2, N), Zero);

					// If the point inside all of the edges it is inside.
					XMVECTOR Intersection = XMVectorAndInt(XMVectorAndInt(Inside0, Inside1), Inside2);

					bool inside = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					// Find the nearest point on each edge.

					// Edge 0,1
					XMVECTOR Point1 = wi::math::ClosestPointOnLineSegment(p0, p1, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point1)), RadiusSq));

					// Edge 1,2
					XMVECTOR Point2 = wi::math::ClosestPointOnLineSegment(p1, p2, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point2)), RadiusSq));

					// Edge 2,0
					XMVECTOR Point3 = wi::math::ClosestPointOnLineSegment(p2, p0, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point3)), RadiusSq));

					bool intersects = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					if (intersects)
					{
						XMVECTOR bestPoint = Point0;
						if (!inside)
						{
							// If the sphere center's projection on the triangle plane is not within the triangle,
							//	determine the closest point on triangle to the sphere center
							float bestDist = XMVectorGetX(XMVector3LengthSq(Point1 - Center));
							bestPoint = Point1;

							float d = XMVectorGetX(XMVector3LengthSq(Point2 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point2;
							}
							d = XMVectorGetX(XMVector3LengthSq(Point3 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point3;
							}
						}
						XMVECTOR intersectionVec = Center - bestPoint;
						XMVECTOR intersectionVecLen = XMVector3Length(intersectionVec);

						float lenX = XMVectorGetX(intersectionVecLen);
						float depth = capsule.radius - lenX;
						if (depth > result.depth)
						{
							result.entity = entity;
							XMStoreFloat3(&result.position, bestPoint);
							if (lenX > FLT_EPSILON)
							{
								result.depth = depth;
								XMStoreFloat3(&result.normal, intersectionVec / intersectionVecLen);
							} 
							else 
							{
								// The line segment that makes the spine of the capsule has 
								// intersected the triangle plane, so interSectionVec ~= Zero, 
								// and depth ~= capsule.radius.  Use the triangle normal.
								XMVECTOR CandNorm; 
								if (onBackside)
								{
									CandNorm = N;
								} else 
								{
									CandNorm = XMVectorNegate(N);
								}
								XMStoreFloat3(&result.normal, CandNorm);

								// If the capsule has penetrated enough to intersect the spine, the
								// depth is calculated from closest point on the spine, not from the
								// actual endpoint, so the real depth may be greater, depending on the
								// orientation of the capsule relative to the triangle normal.
								// For simplicity, we assume the penetrating endpoint is the one closest
								// to Center, and we project the distance from Center to the closest endpoint
								// onto the normal.
								XMVECTOR A_C = XMVector3LengthSq(Center - A);
								XMVECTOR B_C = XMVector3LengthSq(Center - B);
								XMVECTOR CDiff;
								if (XMVector3Less(A_C, B_C)) 
								{
									CDiff = XMVectorSubtract(A, Center);
								}
								else 
								{
									CDiff = XMVectorSubtract(B, Center);
								}
								XMVECTOR CDiffOnN = XMVectorMultiply(XMVector3Dot(CDiff, N), CDiff);
								result.depth = depth + XMVectorGetX(XMVector3Length(CDiffOnN));
							}

							XMVECTOR vel = bestPoint - XMVector3Transform(XMVector3Transform(bestPoint, objectMat_Inverse), objectMatPrev);
							XMStoreFloat3(&result.velocity, vel);

							result.subsetIndex = (int)subsetIndex;
						}
					}
				};

				if (mesh->bvh.IsValid())
				{
					XMFLOAT3 base_local;
					XMFLOAT3 tip_local;
					float radius_local;
					XMStoreFloat3(&base_local, XMVector3Transform(XMLoadFloat3(&capsule.base), objectMat_Inverse));
					XMStoreFloat3(&tip_local, XMVector3Transform(XMLoadFloat3(&capsule.tip), objectMat_Inverse));
					XMStoreFloat(&radius_local, XMVector3Length(XMVector3TransformNormal(XMLoadFloat(&capsule.radius), objectMat_Inverse)));
					AABB capsule_local_aabb = Capsule(base_local, tip_local, radius_local).getAABB();

					mesh->bvh.Intersects(capsule_local_aabb, 0, [&](uint32_t index){
						const AABB& leaf = mesh->bvh_leaf_aabbs[index];
						const uint32_t triangleIndex = leaf.layerMask;
						const uint32_t subsetIndex = leaf.userdata;
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							return;
						const uint32_t indexOffset = subset.indexOffset;
						intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
					});
				}
				else
				{
					// Brute-force intersection test:
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh->GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							continue;
						const uint32_t indexOffset = subset.indexOffset;
						const uint32_t triangleCount = subset.indexCount / 3;
						for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
						{
							intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
						}
					}
				}

			}
		}

		if (filterMask & FILTER_RAGDOLL)
		{
			for (size_t i = 0; i < humanoids.GetCount(); ++i)
			{
				Entity entity = humanoids.GetEntity(i);
				const LayerComponent* layer = layers.GetComponent(entity);
				if (layer != nullptr && (layer->GetLayerMask() & layerMask) == 0)
					continue;

				const HumanoidComponent& humanoid = humanoids[i];
				if (humanoid.IsIntersectionDisabled())
					continue;
				if (!humanoid.ragdoll_bounds.intersects(capsule.getAABB()))
					continue;

				for (auto& bp : humanoid.ragdoll_bodyparts)
				{
					XMFLOAT3 position = {};
					XMFLOAT3 normal = {};
					float depth = {};
					if (capsule.intersects(bp.capsule, position, normal, depth) && depth > result.depth)
					{
						result.depth = depth;
						result.entity = entity;
						result.humanoid_bone = bp.bone;
						result.normal = normal;
						result.velocity = {};
						result.position = position;
						result.subsetIndex = -1;
					}
				}
			}
		}

		result.orientation = capsule.GetPlacementOrientation(result.position, result.normal);

		return result;
	}
	void Scene::IntersectsAll(wi::vector<CapsuleIntersectionResult>& results, const Capsule& capsule, uint32_t filterMask, uint32_t layerMask, uint32_t lod) const
	{
		const XMVECTOR Base = XMLoadFloat3(&capsule.base);
		const XMVECTOR Tip = XMLoadFloat3(&capsule.tip);
		const XMVECTOR Radius = XMVectorReplicate(capsule.radius);
		const XMVECTOR Axis = XMVector3Normalize(Tip - Base);
		const XMVECTOR LineEndOffset = Axis * Radius;
		const XMVECTOR A = Base + LineEndOffset;
		const XMVECTOR B = Tip - LineEndOffset;
		const XMVECTOR RadiusSq = XMVectorMultiply(Radius, Radius);
		const AABB capsule_aabb = capsule.getAABB();

		if ((filterMask & FILTER_COLLIDER) && collider_bvh.IsValid())
		{
			collider_bvh.Intersects(capsule_aabb, 0, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				if ((collider.layerMask & layerMask) == 0)
					return;

				float dist = 0;
				XMFLOAT3 direction = {};
				XMFLOAT3 position = {};
				bool intersects = false;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					intersects = capsule.intersects(collider.sphere, dist, direction);
					XMStoreFloat3(&position, XMLoadFloat3(&collider.sphere.center) + XMLoadFloat3(&direction) * dist);
					break;
				case ColliderComponent::Shape::Capsule:
					intersects = capsule.intersects(collider.capsule, position, direction, dist);
					break;
				case ColliderComponent::Shape::Plane:
					intersects = capsule.intersects(collider.plane, dist, direction);
					break;
				}

				if (intersects)
				{
					CapsuleIntersectionResult result;
					result.depth = dist;
					result.entity = colliders.GetEntity(collider_index);
					result.normal = direction;
					result.position = position;
					result.velocity = {};
					result.orientation = capsule.GetPlacementOrientation(result.position, result.normal);
					results.push_back(result);
				}
			});
		}

		if (filterMask & FILTER_OBJECT_ALL)
		{
			const size_t objectCount = std::min(objects.GetCount(), aabb_objects.size());
			for (size_t objectIndex = 0; objectIndex < objectCount; ++objectIndex)
			{
				const AABB& aabb = aabb_objects[objectIndex];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				if (capsule_aabb.intersects(aabb) == AABB::INTERSECTION_TYPE::OUTSIDE)
					continue;

				const ObjectComponent& object = objects[objectIndex];

				if (object.meshID == INVALID_ENTITY)
					continue;
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;

				const MeshComponent* mesh = meshes.GetComponent(object.meshID);
				if (mesh == nullptr)
					continue;

				const Entity entity = objects.GetEntity(objectIndex);
				const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
				const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
				const XMMATRIX objectMatPrev = XMLoadFloat4x4(&matrix_objects_prev[objectIndex]);
				const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;
				const XMMATRIX objectMat_Inverse = XMMatrixInverse(nullptr, objectMat);

				auto intersect_triangle = [&](uint32_t subsetIndex, uint32_t indexOffset, uint32_t triangleIndex, bool doubleSided)
				{
					const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
					const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
					const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

					XMVECTOR p0;
					XMVECTOR p1;
					XMVECTOR p2;
					if (softbody != nullptr && !softbody->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *softbody, i0);
						p1 = SkinVertex(*mesh, *softbody, i1);
						p2 = SkinVertex(*mesh, *softbody, i2);
					}
					else if (armature != nullptr && !armature->boneData.empty())
					{
						p0 = SkinVertex(*mesh, *armature, i0);
						p1 = SkinVertex(*mesh, *armature, i1);
						p2 = SkinVertex(*mesh, *armature, i2);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}
					else
					{
						p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
						p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
						p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
						p0 = XMVector3Transform(p0, objectMat);
						p1 = XMVector3Transform(p1, objectMat);
						p2 = XMVector3Transform(p2, objectMat);
					}

					XMFLOAT3 min, max;
					XMStoreFloat3(&min, XMVectorMin(p0, XMVectorMin(p1, p2)));
					XMStoreFloat3(&max, XMVectorMax(p0, XMVectorMax(p1, p2)));
					AABB aabb_triangle(min, max);
					if (capsule_aabb.intersects(aabb_triangle) == AABB::OUTSIDE)
						return;

					// Compute the plane of the triangle (has to be normalized).
					XMVECTOR N = XMVector3Normalize(XMVector3Cross(p1 - p0, p2 - p0));

					XMVECTOR ReferencePoint;
					XMVECTOR d = XMVector3Normalize(B - A);
					if (std::abs(XMVectorGetX(XMVector3Dot(N, d))) < FLT_EPSILON)
					{
						// Capsule line cannot be intersected with triangle plane (they are parallel)
						//	In this case, just take a point from triangle
						ReferencePoint = p0;
					}
					else
					{
						// Intersect capsule line with triangle plane:
						XMVECTOR t = XMVector3Dot(N, (Base - p0) / XMVectorAbs(XMVector3Dot(N, d)));
						XMVECTOR LinePlaneIntersection = Base + d * t;

						// Compute the cross products of the vector from the base of each edge to 
						// the point with each edge vector.
						XMVECTOR C0 = XMVector3Cross(XMVectorSubtract(LinePlaneIntersection, p0), XMVectorSubtract(p1, p0));
						XMVECTOR C1 = XMVector3Cross(XMVectorSubtract(LinePlaneIntersection, p1), XMVectorSubtract(p2, p1));
						XMVECTOR C2 = XMVector3Cross(XMVectorSubtract(LinePlaneIntersection, p2), XMVectorSubtract(p0, p2));

						// If the cross product points in the same direction as the normal the the
						// point is inside the edge (it is zero if is on the edge).
						XMVECTOR Zero = XMVectorZero();
						XMVECTOR Inside0 = XMVectorLessOrEqual(XMVector3Dot(C0, N), Zero);
						XMVECTOR Inside1 = XMVectorLessOrEqual(XMVector3Dot(C1, N), Zero);
						XMVECTOR Inside2 = XMVectorLessOrEqual(XMVector3Dot(C2, N), Zero);

						// If the point inside all of the edges it is inside.
						XMVECTOR Intersection = XMVectorAndInt(XMVectorAndInt(Inside0, Inside1), Inside2);

						bool inside = XMVectorGetIntX(Intersection) != 0;

						if (inside)
						{
							ReferencePoint = LinePlaneIntersection;
						}
						else
						{
							// Find the nearest point on each edge.

							// Edge 0,1
							XMVECTOR Point1 = wi::math::ClosestPointOnLineSegment(p0, p1, LinePlaneIntersection);

							// Edge 1,2
							XMVECTOR Point2 = wi::math::ClosestPointOnLineSegment(p1, p2, LinePlaneIntersection);

							// Edge 2,0
							XMVECTOR Point3 = wi::math::ClosestPointOnLineSegment(p2, p0, LinePlaneIntersection);

							ReferencePoint = Point1;
							float bestDist = XMVectorGetX(XMVector3LengthSq(Point1 - LinePlaneIntersection));
							float d = abs(XMVectorGetX(XMVector3LengthSq(Point2 - LinePlaneIntersection)));
							if (d < bestDist)
							{
								bestDist = d;
								ReferencePoint = Point2;
							}
							d = abs(XMVectorGetX(XMVector3LengthSq(Point3 - LinePlaneIntersection)));
							if (d < bestDist)
							{
								bestDist = d;
								ReferencePoint = Point3;
							}
						}


					}

					// Place a sphere on closest point on line segment to intersection:
					XMVECTOR Center = wi::math::ClosestPointOnLineSegment(A, B, ReferencePoint);

					// Assert that the triangle is not degenerate.
					assert(!XMVector3Equal(N, XMVectorZero()));

					// Find the nearest feature on the triangle to the sphere.
					XMVECTOR Dist = XMVector3Dot(XMVectorSubtract(Center, p0), N);

					bool onBackside = XMVectorGetX(Dist) > 0;
					if (!doubleSided && onBackside)
						return; // pass through back faces

					// If the center of the sphere is farther from the plane of the triangle than
					// the radius of the sphere, then there cannot be an intersection.
					XMVECTOR NoIntersection = XMVectorLess(Dist, XMVectorNegate(Radius));
					NoIntersection = XMVectorOrInt(NoIntersection, XMVectorGreater(Dist, Radius));

					// Project the center of the sphere onto the plane of the triangle.
					XMVECTOR Point0 = XMVectorNegativeMultiplySubtract(N, Dist, Center);

					// Is it inside all the edges? If so we intersect because the distance 
					// to the plane is less than the radius.
					//XMVECTOR Intersection = DirectX::Internal::PointOnPlaneInsideTriangle(Point0, p0, p1, p2);

					// Compute the cross products of the vector from the base of each edge to 
					// the point with each edge vector.
					XMVECTOR C0 = XMVector3Cross(XMVectorSubtract(Point0, p0), XMVectorSubtract(p1, p0));
					XMVECTOR C1 = XMVector3Cross(XMVectorSubtract(Point0, p1), XMVectorSubtract(p2, p1));
					XMVECTOR C2 = XMVector3Cross(XMVectorSubtract(Point0, p2), XMVectorSubtract(p0, p2));

					// If the cross product points in the same direction as the normal the the
					// point is inside the edge (it is zero if is on the edge).
					XMVECTOR Zero = XMVectorZero();
					XMVECTOR Inside0 = XMVectorLessOrEqual(XMVector3Dot(C0, N), Zero);
					XMVECTOR Inside1 = XMVectorLessOrEqual(XMVector3Dot(C1, N), Zero);
					XMVECTOR Inside2 = XMVectorLessOrEqual(XMVector3Dot(C2, N), Zero);

					// If the point inside all of the edges it is inside.
					XMVECTOR Intersection = XMVectorAndInt(XMVectorAndInt(Inside0, Inside1), Inside2);

					bool inside = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					// Find the nearest point on each edge.

					// Edge 0,1
					XMVECTOR Point1 = wi::math::ClosestPointOnLineSegment(p0, p1, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point1)), RadiusSq));

					// Edge 1,2
					XMVECTOR Point2 = wi::math::ClosestPointOnLineSegment(p1, p2, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point2)), RadiusSq));

					// Edge 2,0
					XMVECTOR Point3 = wi::math::ClosestPointOnLineSegment(p2, p0, Center);

					// If the distance to the center of the sphere to the point is less than 
					// the radius of the sphere then it must intersect.
					Intersection = XMVectorOrInt(Intersection, XMVectorLessOrEqual(XMVector3LengthSq(XMVectorSubtract(Center, Point3)), RadiusSq));

					bool intersects = XMVector4EqualInt(XMVectorAndCInt(Intersection, NoIntersection), XMVectorTrueInt());

					if (intersects)
					{
						XMVECTOR bestPoint = Point0;
						if (!inside)
						{
							// If the sphere center's projection on the triangle plane is not within the triangle,
							//	determine the closest point on triangle to the sphere center
							float bestDist = XMVectorGetX(XMVector3LengthSq(Point1 - Center));
							bestPoint = Point1;

							float d = XMVectorGetX(XMVector3LengthSq(Point2 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point2;
							}
							d = XMVectorGetX(XMVector3LengthSq(Point3 - Center));
							if (d < bestDist)
							{
								bestDist = d;
								bestPoint = Point3;
							}
						}
						XMVECTOR intersectionVec = Center - bestPoint;
						XMVECTOR intersectionVecLen = XMVector3Length(intersectionVec);

						float lenX = XMVectorGetX(intersectionVecLen);
						float depth = capsule.radius - lenX;

						{
							CapsuleIntersectionResult result;
							result.entity = entity;
							XMStoreFloat3(&result.position, bestPoint);
							if (lenX > FLT_EPSILON)
							{
								result.depth = depth;
								XMStoreFloat3(&result.normal, intersectionVec / intersectionVecLen);
							}
							else
							{
								// The line segment that makes the spine of the capsule has 
								// intersected the triangle plane, so interSectionVec ~= Zero, 
								// and depth ~= capsule.radius.  Use the triangle normal.
								XMVECTOR CandNorm;
								if (onBackside)
								{
									CandNorm = N;
								}
								else
								{
									CandNorm = XMVectorNegate(N);
								}
								XMStoreFloat3(&result.normal, CandNorm);

								// If the capsule has penetrated enough to intersect the spine, the
								// depth is calculated from closest point on the spine, not from the
								// actual endpoint, so the real depth may be greater, depending on the
								// orientation of the capsule relative to the triangle normal.
								// For simplicity, we assume the penetrating endpoint is the one closest
								// to Center, and we project the distance from Center to the closest endpoint
								// onto the normal.
								XMVECTOR A_C = XMVector3LengthSq(Center - A);
								XMVECTOR B_C = XMVector3LengthSq(Center - B);
								XMVECTOR CDiff;
								if (XMVector3Less(A_C, B_C))
								{
									CDiff = XMVectorSubtract(A, Center);
								}
								else
								{
									CDiff = XMVectorSubtract(B, Center);
								}
								XMVECTOR CDiffOnN = XMVectorMultiply(XMVector3Dot(CDiff, N), CDiff);
								result.depth = depth + XMVectorGetX(XMVector3Length(CDiffOnN));
							}

							XMVECTOR vel = bestPoint - XMVector3Transform(XMVector3Transform(bestPoint, objectMat_Inverse), objectMatPrev);
							XMStoreFloat3(&result.velocity, vel);

							result.subsetIndex = (int)subsetIndex;
							result.orientation = capsule.GetPlacementOrientation(result.position, result.normal);
							results.push_back(result);
						}
					}
				};

				if (mesh->bvh.IsValid())
				{
					XMFLOAT3 base_local;
					XMFLOAT3 tip_local;
					float radius_local;
					XMStoreFloat3(&base_local, XMVector3Transform(XMLoadFloat3(&capsule.base), objectMat_Inverse));
					XMStoreFloat3(&tip_local, XMVector3Transform(XMLoadFloat3(&capsule.tip), objectMat_Inverse));
					XMStoreFloat(&radius_local, XMVector3Length(XMVector3TransformNormal(XMLoadFloat(&capsule.radius), objectMat_Inverse)));
					AABB capsule_local_aabb = Capsule(base_local, tip_local, radius_local).getAABB();

					mesh->bvh.Intersects(capsule_local_aabb, 0, [&](uint32_t index) {
						const AABB& leaf = mesh->bvh_leaf_aabbs[index];
						const uint32_t triangleIndex = leaf.layerMask;
						const uint32_t subsetIndex = leaf.userdata;
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							return;
						const uint32_t indexOffset = subset.indexOffset;
						intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
					});
				}
				else
				{
					// Brute-force intersection test:
					uint32_t first_subset = 0;
					uint32_t last_subset = 0;
					mesh->GetLODSubsetRange(lod, first_subset, last_subset);
					for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
					{
						const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
						if (subset.indexCount == 0)
							continue;
						const uint32_t indexOffset = subset.indexOffset;
						const uint32_t triangleCount = subset.indexCount / 3;
						for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
						{
							intersect_triangle(subsetIndex, indexOffset, triangleIndex, subset.IsDoubleSided());
						}
					}
				}

			}
		}

		if (filterMask & FILTER_RAGDOLL)
		{
			for (size_t i = 0; i < humanoids.GetCount(); ++i)
			{
				Entity entity = humanoids.GetEntity(i);
				const LayerComponent* layer = layers.GetComponent(entity);
				if (layer != nullptr && (layer->GetLayerMask() & layerMask) == 0)
					continue;

				const HumanoidComponent& humanoid = humanoids[i];
				if (humanoid.IsIntersectionDisabled())
					continue;
				if (!humanoid.ragdoll_bounds.intersects(capsule.getAABB()))
					continue;

				for (auto& bp : humanoid.ragdoll_bodyparts)
				{
					XMFLOAT3 position = {};
					XMFLOAT3 normal = {};
					float depth = {};
					if (capsule.intersects(bp.capsule, position, normal, depth))
					{
						CapsuleIntersectionResult result;
						result.depth = depth;
						result.entity = entity;
						result.humanoid_bone = bp.bone;
						result.normal = normal;
						result.velocity = {};
						result.position = position;
						result.subsetIndex = -1;
						result.orientation = capsule.GetPlacementOrientation(result.position, result.normal);
						results.push_back(result);
					}
				}
			}
		}
	}

	void Scene::VoxelizeObject(size_t objectIndex, wi::VoxelGrid& grid, bool subtract, uint32_t lod)
	{
		if (objectIndex >= objects.GetCount() || objectIndex >= aabb_objects.size())
			return;
		if (aabb_objects[objectIndex].intersects(grid.get_aabb()) == wi::primitive::AABB::OUTSIDE)
			return;
		const ObjectComponent& object = objects[objectIndex];
		const MeshComponent* mesh = meshes.GetComponent(object.meshID);
		if (mesh == nullptr)
			return;
		const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object.meshID);
		const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
		const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;

		uint32_t first_subset = 0;
		uint32_t last_subset = 0;
		mesh->GetLODSubsetRange(lod, first_subset, last_subset);
		for (uint32_t subsetIndex = first_subset; subsetIndex < last_subset; ++subsetIndex)
		{
			const MeshComponent::MeshSubset& subset = mesh->subsets[subsetIndex];
			if (subset.indexCount == 0)
				continue;
			const uint32_t indexOffset = subset.indexOffset;
			const uint32_t triangleCount = subset.indexCount / 3;

			for (uint32_t triangleIndex = 0; triangleIndex < triangleCount; ++triangleIndex)
			{
				const uint32_t i0 = mesh->indices[indexOffset + triangleIndex * 3 + 0];
				const uint32_t i1 = mesh->indices[indexOffset + triangleIndex * 3 + 1];
				const uint32_t i2 = mesh->indices[indexOffset + triangleIndex * 3 + 2];

				XMVECTOR p0;
				XMVECTOR p1;
				XMVECTOR p2;
				if (softbody != nullptr && !softbody->boneData.empty())
				{
					p0 = SkinVertex(*mesh, *softbody, i0);
					p1 = SkinVertex(*mesh, *softbody, i1);
					p2 = SkinVertex(*mesh, *softbody, i2);
				}
				else if (armature != nullptr && !armature->boneData.empty())
				{
					p0 = SkinVertex(*mesh, *armature, i0);
					p1 = SkinVertex(*mesh, *armature, i1);
					p2 = SkinVertex(*mesh, *armature, i2);
					p0 = XMVector3Transform(p0, objectMat);
					p1 = XMVector3Transform(p1, objectMat);
					p2 = XMVector3Transform(p2, objectMat);
				}
				else
				{
					p0 = XMLoadFloat3(&mesh->vertex_positions[i0]);
					p1 = XMLoadFloat3(&mesh->vertex_positions[i1]);
					p2 = XMLoadFloat3(&mesh->vertex_positions[i2]);
					p0 = XMVector3Transform(p0, objectMat);
					p1 = XMVector3Transform(p1, objectMat);
					p2 = XMVector3Transform(p2, objectMat);
				}

				grid.inject_triangle(p0, p1, p2, subtract);
			}
		}
	}
	
	void Scene::VoxelizeScene(wi::VoxelGrid& voxelgrid, bool subtract, uint32_t filterMask, uint32_t layerMask, uint32_t lod)
	{
		wi::jobsystem::context ctx;
		if ((filterMask & FILTER_COLLIDER))
		{
			for (size_t i = 0; i < collider_count_cpu; ++i)
			{
				const ColliderComponent& collider = colliders_cpu[i];

				if ((collider.layerMask & layerMask) == 0)
					continue;

				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
				{
					Sphere sphere = collider.sphere;
					wi::jobsystem::Execute(ctx, [&voxelgrid, subtract, sphere](wi::jobsystem::JobArgs args) {
						voxelgrid.inject_sphere(sphere, subtract);
						});
				}
				break;
				case ColliderComponent::Shape::Capsule:
				{
					Capsule capsule = collider.capsule;
					wi::jobsystem::Execute(ctx, [&voxelgrid, subtract, capsule](wi::jobsystem::JobArgs args) {
						voxelgrid.inject_capsule(capsule, subtract);
						});
				}
				break;
				case ColliderComponent::Shape::Plane:
				{
					XMMATRIX planeMatrix = XMMatrixInverse(nullptr, XMLoadFloat4x4(&collider.plane.projection));
					XMVECTOR P0 = XMVector3Transform(XMVectorSet(-1, 0, -1, 1), planeMatrix);
					XMVECTOR P1 = XMVector3Transform(XMVectorSet(1, 0, -1, 1), planeMatrix);
					XMVECTOR P2 = XMVector3Transform(XMVectorSet(1, 0, 1, 1), planeMatrix);
					XMVECTOR P3 = XMVector3Transform(XMVectorSet(-1, 0, 1, 1), planeMatrix);
					wi::jobsystem::Execute(ctx, [&voxelgrid, subtract, P0, P1, P2, P3](wi::jobsystem::JobArgs args) {
						voxelgrid.inject_triangle(P0, P1, P2, subtract);
						voxelgrid.inject_triangle(P0, P2, P3, subtract);
						});
				}
				break;
				}
			}
		}
		if (filterMask & FILTER_OBJECT_ALL)
		{
			for (size_t i = 0; i < objects.GetCount(); ++i)
			{
				const ObjectComponent& object = objects[i];
				if ((filterMask & object.GetFilterMask()) == 0)
					continue;
				const AABB& aabb = aabb_objects[i];
				if ((layerMask & aabb.layerMask) == 0)
					continue;
				wi::jobsystem::Execute(ctx, [this, &voxelgrid, subtract, lod, i](wi::jobsystem::JobArgs args) {
					VoxelizeObject(i, voxelgrid, subtract, lod);
					});
			}
		}
		wi::jobsystem::Wait(ctx);
	}

	XMFLOAT3 Scene::GetPositionOnSurface(Entity objectEntity, int vertexID0, int vertexID1, int vertexID2, const XMFLOAT2& bary) const
	{
		const ObjectComponent* object = objects.GetComponent(objectEntity);
		if (object == nullptr || object->meshID == INVALID_ENTITY)
			return XMFLOAT3(0, 0, 0);
		const MeshComponent* mesh = meshes.GetComponent(object->meshID);
		if (mesh == nullptr)
			return XMFLOAT3(0, 0, 0);

		const SoftBodyPhysicsComponent* softbody = softbodies.GetComponent(object->meshID);
		const ArmatureComponent* armature = mesh->IsSkinned() ? armatures.GetComponent(mesh->armatureID) : nullptr;

		XMVECTOR P;
		XMVECTOR p0;
		XMVECTOR p1;
		XMVECTOR p2;
		if (softbody != nullptr && !softbody->boneData.empty())
		{
			p0 = SkinVertex(*mesh, *softbody, vertexID0);
			p1 = SkinVertex(*mesh, *softbody, vertexID1);
			p2 = SkinVertex(*mesh, *softbody, vertexID2);
			P = XMVectorBaryCentric(p0, p1, p2, bary.x, bary.y);
		}
		else if (armature != nullptr && !armature->boneData.empty())
		{
			p0 = SkinVertex(*mesh, *armature, vertexID0);
			p1 = SkinVertex(*mesh, *armature, vertexID1);
			p2 = SkinVertex(*mesh, *armature, vertexID2);

			P = XMVectorBaryCentric(p0, p1, p2, bary.x, bary.y);
			const size_t objectIndex = objects.GetIndex(objectEntity);
			const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
			P = XMVector3Transform(P, objectMat);
		}
		else
		{
			p0 = XMLoadFloat3(&mesh->vertex_positions[vertexID0]);
			p1 = XMLoadFloat3(&mesh->vertex_positions[vertexID1]);
			p2 = XMLoadFloat3(&mesh->vertex_positions[vertexID2]);

			P = XMVectorBaryCentric(p0, p1, p2, bary.x, bary.y);
			const size_t objectIndex = objects.GetIndex(objectEntity);
			const XMMATRIX objectMat = XMLoadFloat4x4(&matrix_objects[objectIndex]);
			P = XMVector3Transform(P, objectMat);
		}

		XMFLOAT3 result;
		XMStoreFloat3(&result, P);
		return result;
	}

	void Scene::ResetPose(Entity entity)
	{
		// All child armatures will be also calling ResetPose, in case you give a parent entity of them, for convenience:
		for (size_t i = 0; i < armatures.GetCount(); ++i)
		{
			Entity armatureEntity = armatures.GetEntity(i);
			if (Entity_IsDescendant(armatureEntity, entity))
			{
				ResetPose(armatureEntity);
			}
		}

		const ArmatureComponent* armature = armatures.GetComponent(entity);
		if (armature == nullptr)
			return;

		XMMATRIX W = XMMatrixIdentity();
		const TransformComponent* armature_transform = transforms.GetComponent(entity);
		if (armature_transform != nullptr)
		{
			W = XMLoadFloat4x4(&armature_transform->world);
		}

		for (size_t i = 0; i < armature->boneCollection.size(); ++i)
		{
			Entity bone = armature->boneCollection[i];
			TransformComponent* transform = transforms.GetComponent(bone);
			if (transform != nullptr)
			{
				transform->ClearTransform();
				transform->MatrixTransform(XMMatrixInverse(nullptr, XMLoadFloat4x4(&armature->inverseBindMatrices[i])) * W);
				transform->UpdateTransform();
			}
		}

		// Only re-attach after all transforms updated, because order of bone collection is not guaranteed to be parent->child!
		//	This fixes resetpose for Mixamo rigs
		for (size_t i = 0; i < armature->boneCollection.size(); ++i)
		{
			Entity bone = armature->boneCollection[i];
			TransformComponent* transform = transforms.GetComponent(bone);
			if (transform != nullptr)
			{
				const HierarchyComponent* hier = hierarchy.GetComponent(bone);
				if (hier != nullptr && hier->parentID != INVALID_ENTITY)
				{
					Component_Attach(bone, hier->parentID, false);
				}
			}
		}
	}

	XMFLOAT3 Scene::GetOceanPosAt(const XMFLOAT3& worldPosition) const
	{
		if (!ocean.IsValid())
			return worldPosition;
		return ocean.GetDisplacedPosition(worldPosition);
	}

	uint32_t Scene::ComputeObjectLODForView(const ObjectComponent& object, const AABB& aabb, const MeshComponent& mesh, const XMMATRIX& ViewProjection) const
	{
		XMFLOAT4 rect = aabb.ProjectToScreen(ViewProjection);
		float width = rect.z - rect.x;
		float height = rect.w - rect.y;
		float maxdim = std::max(width, height);
		float lod_max = float(mesh.GetLODCount() - 1);
		float lod = clamp(std::log2(1.0f / maxdim) + object.lod_bias, 0.0f, lod_max);
		return uint32_t(lod);
	}

	bool Scene::IsWetmapProcessingRequired() const
	{
		return wetmap_fadeout_time > 0;
	}

	void Scene::PutWaterRipple(const std::string& image, const XMFLOAT3& pos)
	{
		wi::Sprite img(image);
		img.params.enableExtractNormalMap();
		img.params.blendFlag = BLENDMODE_ADDITIVE;
		img.anim.fad = 0.01f;
		img.anim.scaleX = 0.1f;
		img.anim.scaleY = 0.1f;
		img.params.pos = pos;
		img.params.rotation = (wi::random::GetRandom(0, 1000) * 0.001f) * 2 * 3.1415f;
		img.params.siz = XMFLOAT2(1, 1);
		img.params.quality = wi::image::QUALITY_ANISOTROPIC;
		img.params.pivot = XMFLOAT2(0.5f, 0.5f);
		locker.lock();
		waterRipples.push_back(img);
		locker.unlock();
	}
	void Scene::PutWaterRipple(const XMFLOAT3& pos)
	{
		wi::Sprite img;
		img.textureResource.SetTexture(*wi::texturehelper::getWaterRipple());
		img.params.enableExtractNormalMap();
		img.params.blendFlag = BLENDMODE_ADDITIVE;
		img.anim.fad = 0.01f;
		img.anim.scaleX = 0.1f;
		img.anim.scaleY = 0.1f;
		img.params.pos = pos;
		img.params.rotation = (wi::random::GetRandom(0, 1000) * 0.001f) * 2 * 3.1415f;
		img.params.siz = XMFLOAT2(1, 1);
		img.params.quality = wi::image::QUALITY_ANISOTROPIC;
		img.params.pivot = XMFLOAT2(0.5f, 0.5f);
		locker.lock();
		waterRipples.push_back(img);
		locker.unlock();
	}

	// ---- GGMAX 3.107: fresh-streamout guard instrument (see RunMeshUpdateSystem) -------------
	// Every time a held mesh is found with an unwritten streamout half, the event is counted and
	// kept in a small ring - with how many rendered frames ago its ARMATURE got its first pose.
	// 0 = in this same frame, i.e. by a render-less Scene::Update - the mechanism the fix's
	// comment names, printed as a number. (A bare "was it posed" flag is useless here: a held
	// armature is always already posed, by construction - the 3.107 review caught exactly that.)
	// gg_skin_fresh_guard = false is the harness A/B lever: the event is still counted but the
	// mesh stays held, i.e. the pre-3.107 behaviour.
	bool gg_skin_fresh_guard = true;
	std::atomic<uint32_t> gg_skin_fresh_total{ 0 };
	uint32_t gg_skin_drawn_garbage = 0;
	uint32_t gg_skin_drawn_stale = 0;
	uint32_t gg_skin_sameframe_updates = 0;
	struct GGSkinFreshEvent { uint32_t frame; wi::ecs::Entity mesh; wi::ecs::Entity armature; uint32_t posedAgo; uint8_t guard; };
	static GGSkinFreshEvent gg_skin_fresh_ring[8];
	static uint32_t gg_skin_fresh_ring_n = 0;
	static wi::SpinLock gg_skin_fresh_lock;
	void gg_skin_fresh_note(wi::ecs::Entity mesh, wi::ecs::Entity armature)
	{
		gg_skin_fresh_total.fetch_add(1, std::memory_order_relaxed);
		// gg_anim_posed_once is only written in RunAnimationUpdateSystem, which has finished
		// (and been waited on) before RunMeshUpdateSystem runs - concurrent reads are safe.
		const uint64_t fc = GetDevice()->GetFrameCount();
		const auto it = gg_anim_posed_once.find(armature);
		const uint32_t posedAgo = (it == gg_anim_posed_once.end()) ? 0xFFFFFFFFu : (uint32_t)(fc - it->second);
		GGSkinFreshEvent e = { (uint32_t)fc, mesh, armature, posedAgo, (uint8_t)(gg_skin_fresh_guard ? 1 : 0) };
		gg_skin_fresh_lock.lock();
		gg_skin_fresh_ring[gg_skin_fresh_ring_n % 8] = e;
		gg_skin_fresh_ring_n++;
		gg_skin_fresh_lock.unlock();
	}
	int gg_skin_fresh_report(char* out, int size)
	{
		const Scene& scene = GetScene();
		int w = _snprintf(out, size,
			"SKIN PING-PONG GUARDS (3.107): guard=%d  (1 = fixed; 0 = pre-3.107 behaviour for A/B)\n"
			"  freshEvents=%u      held mesh found with an unwritten streamout half (guard 1 skins it anyway)\n"
			"  drawnGarbage=%u     render truth: held meshes DRAWN from an unwritten half - the splayed character\n"
			"  drawnStale=%u       render truth: held meshes DRAWN from an older pose than the newest written\n"
			"  sameFrameUpdates=%u scene updates that were not the first of their frame (editor pick refresh, deletes)\n",
			gg_skin_fresh_guard ? 1 : 0, gg_skin_fresh_total.load(std::memory_order_relaxed),
			gg_skin_drawn_garbage, gg_skin_drawn_stale, gg_skin_sameframe_updates);
		gg_skin_fresh_lock.lock();
		const uint32_t n = gg_skin_fresh_ring_n;
		GGSkinFreshEvent ring[8];
		std::memcpy(ring, gg_skin_fresh_ring, sizeof(ring));
		gg_skin_fresh_lock.unlock();
		const uint32_t first = n > 8 ? n - 8 : 0;
		for (uint32_t i = first; i < n && w > 0 && w < size - 160; ++i)
		{
			const GGSkinFreshEvent& e = ring[i % 8];
			const NameComponent* nm = scene.names.GetComponent(e.mesh);
			char ago[24];
			if (e.posedAgo == 0xFFFFFFFFu) _snprintf(ago, sizeof(ago), "never");
			else _snprintf(ago, sizeof(ago), "%u", e.posedAgo);
			ago[sizeof(ago) - 1] = 0;
			w += _snprintf(out + w, size - w, "  frame %u mesh %llu '%s' armature %llu firstPosedFramesAgo=%s guard=%d\n",
				e.frame, (unsigned long long)e.mesh, nm ? nm->name.c_str() : "?", (unsigned long long)e.armature,
				ago, e.guard);
		}
		if (size > 0) out[size - 1] = 0;
		return w;
	}

	bool gg_anim_armature_held(const Scene& scene, wi::ecs::Entity armatureID)
	{
		// Empty vector = Reduction Scale off, or the post-load grace is still running.
		if (gg_anim_armature_update.empty() || armatureID == wi::ecs::INVALID_ENTITY) return false;
		const size_t ai = scene.armatures.GetIndex(armatureID);
		return (ai < gg_anim_armature_update.size() && gg_anim_armature_update[ai] == 0);
	}

	XMVECTOR SkinVertex(const MeshComponent& mesh, const wi::vector<ShaderTransform>& boneData, uint32_t index, XMVECTOR* N)
	{
		XMVECTOR P = XMLoadFloat3(&mesh.vertex_positions[index]);

		const uint32_t influence_div4 = mesh.GetBoneInfluenceDiv4();

		XMVECTOR skinnedP = XMVectorZero();
		XMVECTOR skinnedN = XMVectorZero();
		for (uint32_t influence = 0; influence < influence_div4; ++influence)
		{
			const XMUINT4& ind = influence == 0 ? mesh.vertex_boneindices[index] : mesh.vertex_boneindices2[index];
			const XMFLOAT4& wei = influence == 0 ? mesh.vertex_boneweights[index]: mesh.vertex_boneweights2[index];

			const XMFLOAT4X4 mat[] = {
				boneData[ind.x].GetMatrix(),
				boneData[ind.y].GetMatrix(),
				boneData[ind.z].GetMatrix(),
				boneData[ind.w].GetMatrix(),
			};
			const XMMATRIX M[] = {
				XMMatrixTranspose(XMLoadFloat4x4(&mat[0])),
				XMMatrixTranspose(XMLoadFloat4x4(&mat[1])),
				XMMatrixTranspose(XMLoadFloat4x4(&mat[2])),
				XMMatrixTranspose(XMLoadFloat4x4(&mat[3])),
			};

			skinnedP += XMVector3Transform(P, M[0]) * wei.x;
			skinnedP += XMVector3Transform(P, M[1]) * wei.y;
			skinnedP += XMVector3Transform(P, M[2]) * wei.z;
			skinnedP += XMVector3Transform(P, M[3]) * wei.w;

			if (N != nullptr)
			{
				*N = XMLoadFloat3(&mesh.vertex_normals[index]);
				skinnedN += XMVector3TransformNormal(*N, M[0]) * wei.x;
				skinnedN += XMVector3TransformNormal(*N, M[1]) * wei.y;
				skinnedN += XMVector3TransformNormal(*N, M[2]) * wei.z;
				skinnedN += XMVector3TransformNormal(*N, M[3]) * wei.w;
			}
		}

		P = skinnedP;

		if (N != nullptr)
		{
			*N = XMVector3Normalize(skinnedN);
		}

		return P;
	}
	XMVECTOR SkinVertex(const MeshComponent& mesh, const ArmatureComponent& armature, uint32_t index, XMVECTOR* N)
	{
		return SkinVertex(mesh, armature.boneData, index, N);
	}
	XMVECTOR SkinVertex(const MeshComponent& mesh, const SoftBodyPhysicsComponent& softbody, uint32_t index, XMVECTOR* N)
	{
		return SkinVertex(mesh, softbody.boneData, index, N);
	}




	Entity LoadModel(const std::string& fileName, const XMMATRIX& transformMatrix, bool attached)
	{
		Entity rootEntity = INVALID_ENTITY;
		if (attached)
		{
			rootEntity = CreateEntity();
		}
		LoadModel2(fileName, transformMatrix, rootEntity);
		return rootEntity;
	}

	Entity LoadModel(Scene& scene, const std::string& fileName, const XMMATRIX& transformMatrix, bool attached)
	{
		Entity rootEntity = INVALID_ENTITY;
		if (attached)
		{
			rootEntity = CreateEntity();
		}
		LoadModel2(scene, fileName, transformMatrix, rootEntity);
		return rootEntity;
	}

	void LoadModel2(const std::string& fileName, const XMMATRIX& transformMatrix, Entity rootEntity)
	{
		Scene scene;
		LoadModel2(scene, fileName, transformMatrix, rootEntity);
		GetScene().Merge(scene);
	}

	void LoadModel2(Scene& scene, const std::string& fileName, const XMMATRIX& transformMatrix, Entity rootEntity)
	{
		wi::Archive archive(fileName, true);
		if (!archive.IsOpen())
			return;

		// Serialize it from file:
		scene.Serialize(archive);

		// First, create new root:
		bool attached = true;
		if (rootEntity == INVALID_ENTITY)
		{
			rootEntity = CreateEntity();
			attached = false;
		}
		scene.transforms.Create(rootEntity);
		scene.layers.Create(rootEntity).layerMask = ~0;

		{
			// Apply the optional transformation matrix to the new scene:

			// Parent all unparented transforms to new root entity
			for (size_t i = 0; i < scene.transforms.GetCount(); ++i)
			{
				Entity entity = scene.transforms.GetEntity(i);
				if (entity != rootEntity && !scene.hierarchy.Contains(entity))
				{
					scene.Component_Attach(entity, rootEntity);
				}
			}

			// The root component is transformed, scene is updated:
			TransformComponent* root_transform = scene.transforms.GetComponent(rootEntity);
			root_transform->MatrixTransform(transformMatrix);

			scene.Update(0);
		}

		if (!attached)
		{
			// In this case, we don't care about the root anymore, so delete it. This will simplify overall hierarchy
			scene.Component_DetachChildren(rootEntity);
			scene.Entity_Remove(rootEntity);
		}
	}

	PickResult Pick(const wi::primitive::Ray& ray, uint32_t filterMask, uint32_t layerMask, const Scene& scene, uint32_t lod)
	{
		return scene.Intersects(ray, filterMask, layerMask, lod);
	}
	SceneIntersectSphereResult SceneIntersectSphere(const wi::primitive::Sphere& sphere, uint32_t filterMask, uint32_t layerMask, const Scene& scene, uint32_t lod)
	{
		return scene.Intersects(sphere, filterMask, layerMask, lod);
	}
	SceneIntersectCapsuleResult SceneIntersectCapsule(const wi::primitive::Capsule& capsule, uint32_t filterMask, uint32_t layerMask, const Scene& scene, uint32_t lod)
	{
		return scene.Intersects(capsule, filterMask, layerMask, lod);
	}


	XMMATRIX Scene::ComputeEntityMatrixRecursive(wi::ecs::Entity entity) const
	{
		const TransformComponent* transform = transforms.GetComponent(entity);
		if (transform == nullptr)
			return XMMatrixIdentity();

		return transform->GetLocalMatrix() * ComputeParentMatrixRecursive(entity);
	}

	XMMATRIX Scene::ComputeParentMatrixRecursive(Entity entity) const
	{
		XMMATRIX parentMatrix = XMMatrixIdentity();

		HierarchyComponent* hier = hierarchy.GetComponent(entity);
		if (hier != nullptr)
		{
			Entity parentID = hier->parentID;
			while (parentID != INVALID_ENTITY)
			{
				TransformComponent* transform_parent = transforms.GetComponent(parentID);
				if (transform_parent == nullptr)
					break;

				parentMatrix *= transform_parent->GetLocalMatrix();

				const HierarchyComponent* hier_recursive = hierarchy.GetComponent(parentID);
				if (hier_recursive != nullptr)
				{
					parentID = hier_recursive->parentID;
				}
				else
				{
					parentID = INVALID_ENTITY;
				}
			}
		}
		return parentMatrix;
	}

	Entity Scene::RetargetAnimation(Entity dst, Entity src, bool bake_data, const Scene* src_scene)
	{
		if (src_scene == nullptr)
			src_scene = this;

		const AnimationComponent* animation_source = src_scene->animations.GetComponent(src);
		if (animation_source == nullptr)
			return INVALID_ENTITY;
		const HumanoidComponent* humanoid_dest = humanoids.GetComponent(dst);
		if (humanoid_dest == nullptr)
			return INVALID_ENTITY;

		bool retarget_valid = false;
		Scene retarget_scene;
		Entity retarget_entity = CreateEntity();
		AnimationComponent& animation = retarget_scene.animations.Create(retarget_entity);
		animation = *animation_source;
		animation.channels.clear();
		animation.samplers.clear();
		animation.retargets.clear();

		for (auto& channel : animation_source->channels)
		{
			bool found = false;
			for (size_t i = 0; (i < src_scene->humanoids.GetCount()) && !found; ++i)
			{
				const HumanoidComponent& humanoid_source = src_scene->humanoids[i];
				for (size_t humanoidBoneIndex = 0; humanoidBoneIndex < arraysize(humanoid_source.bones); ++humanoidBoneIndex)
				{
					Entity bone_source = humanoid_source.bones[humanoidBoneIndex];
					if (bone_source == channel.target)
					{
						Entity bone_dest = humanoid_dest->bones[humanoidBoneIndex];

						TransformComponent* transform_source = src_scene->transforms.GetComponent(bone_source);
						TransformComponent* transform_dest = transforms.GetComponent(bone_dest);
						if (transform_source != nullptr && transform_dest != nullptr)
						{
							retarget_valid = true;
							found = true;

							auto& retarget_channel = animation.channels.emplace_back();
							retarget_channel = channel;
							retarget_channel.target = bone_dest;
							retarget_channel.samplerIndex = (int)animation.samplers.size();

							auto& sampler = animation_source->samplers[channel.samplerIndex];

							auto& retarget_sampler = animation.samplers.emplace_back();
							retarget_sampler = sampler;
							retarget_sampler.backwards_compatibility_data = {};
							retarget_sampler.scene = bake_data ? nullptr : (src_scene == this ? nullptr : src_scene);

							XMMATRIX srcParentMatrix = src_scene->ComputeParentMatrixRecursive(bone_source);
							XMMATRIX srcMatrix = transform_source->GetLocalMatrix() * srcParentMatrix;
							XMMATRIX inverseSrcMatrix = XMMatrixInverse(nullptr, srcMatrix);

							XMMATRIX dstParentMatrix = ComputeParentMatrixRecursive(bone_dest);
							XMMATRIX dstMatrix = transform_dest->GetLocalMatrix() * dstParentMatrix;
							XMMATRIX inverseDstParentMatrix = XMMatrixInverse(nullptr, dstParentMatrix);

							XMMATRIX dstRelativeMatrix = dstMatrix * inverseSrcMatrix;
							XMMATRIX srcRelativeParentMatrix = srcParentMatrix * inverseDstParentMatrix;

							if (bake_data)
							{
								// Create new animation data and bake the retargeted result into it:
								Entity retarget_data_entity = CreateEntity();
								auto& retarget_animation_data = retarget_scene.animation_datas.Create(retarget_data_entity);
								retarget_sampler.data = retarget_data_entity;
								retarget_scene.Component_Attach(retarget_data_entity, retarget_entity);

								auto& animation_data = src_scene->animation_datas.Contains(sampler.data) ? *src_scene->animation_datas.GetComponent(sampler.data) : sampler.backwards_compatibility_data;
								retarget_animation_data = animation_data;

								XMVECTOR S, R, T; // matrix decompose destinations

								switch (channel.path)
								{
								case AnimationComponent::AnimationChannel::Path::SCALE:
									for (size_t offset = 0; offset < retarget_animation_data.keyframe_data.size(); offset += 3)
									{
										XMFLOAT3* data = (XMFLOAT3*)&retarget_animation_data.keyframe_data[offset];
										TransformComponent transform = *transform_source;
										transform.scale_local = *data;
										XMMATRIX localMatrix = dstRelativeMatrix * transform.GetLocalMatrix() * srcRelativeParentMatrix;
										XMMatrixDecompose(&S, &R, &T, localMatrix);
										XMStoreFloat3(data, S);
									}
									break;
								case AnimationComponent::AnimationChannel::Path::ROTATION:
									for (size_t offset = 0; offset < retarget_animation_data.keyframe_data.size(); offset += 4)
									{
										XMFLOAT4* data = (XMFLOAT4*)&retarget_animation_data.keyframe_data[offset];
										TransformComponent transform = *transform_source;
										transform.rotation_local = *data;
										XMMATRIX localMatrix = dstRelativeMatrix * transform.GetLocalMatrix() * srcRelativeParentMatrix;
										XMMatrixDecompose(&S, &R, &T, localMatrix);
										XMStoreFloat4(data, R);
									}
									break;
								case AnimationComponent::AnimationChannel::Path::TRANSLATION:
									for (size_t offset = 0; offset < retarget_animation_data.keyframe_data.size(); offset += 3)
									{
										XMFLOAT3* data = (XMFLOAT3*)&retarget_animation_data.keyframe_data[offset];
										TransformComponent transform = *transform_source;
										transform.translation_local = *data;
										XMMATRIX localMatrix = dstRelativeMatrix * transform.GetLocalMatrix() * srcRelativeParentMatrix;
										XMMatrixDecompose(&S, &R, &T, localMatrix);
										XMStoreFloat3(data, T);
									}
									break;
								default:
									break;
								}
							}
							else
							{
								// Don't bake retarget data, but inform the animation channel of original source data:
								retarget_channel.retargetIndex = (int)animation.retargets.size();
								AnimationComponent::RetargetSourceData& retarget = animation.retargets.emplace_back();
								retarget.source = bone_source;
								XMStoreFloat4x4(&retarget.dstRelativeMatrix, dstRelativeMatrix);
								XMStoreFloat4x4(&retarget.srcRelativeParentMatrix, srcRelativeParentMatrix);
							}
						}

						break;
					}
				}
			}
		}
		if (retarget_valid)
		{
			retarget_scene.Component_Attach(retarget_entity, dst);
			Merge(retarget_scene);
			return retarget_entity;
		}
		return INVALID_ENTITY;
	}

	XMMATRIX Scene::GetRestPose(wi::ecs::Entity entity) const
	{
		if (entity != INVALID_ENTITY)
		{
			for (size_t i = 0; i < armatures.GetCount(); ++i)
			{
				const ArmatureComponent& armature = armatures[i];
				int boneIndex = -1;
				for (auto& x : armature.boneCollection)
				{
					boneIndex++;
					if (x == entity)
					{
						XMMATRIX inverseBindMatrix = XMLoadFloat4x4(armature.inverseBindMatrices.data() + boneIndex);
						XMMATRIX bindMatrix = XMMatrixInverse(nullptr, inverseBindMatrix);
						return bindMatrix;
					}
				}
			}

			const TransformComponent* transform = transforms.GetComponent(entity);
			if (transform != nullptr)
			{
				return XMLoadFloat4x4(&transform->world);
			}
		}
		return XMMatrixIdentity();
	}

	void Scene::StartBuildTopDownHierarchy()
	{
		WaitBuildTopDownHierarchy();

		// GGMAX 3.14: nothing changed since the last build -> the snapshot still describes this
		// hierarchy exactly, so rebuilding it reproduces the same data. Guarded on the SAME pair
		// the consumer validates with, plus the scene pointer (the snapshot is file-scope state
		// shared across Scene instances, so a second scene must never inherit the first's).
		if (gg_hier_cache_snapshot &&
			gg_hier_snapshot_valid &&
			gg_hier_snapshot_scene == this &&
			gg_hier_snapshot_count == hierarchy.GetCount() &&
			gg_hier_snapshot_mutation == gg_hier_mutation_counter.load(std::memory_order_acquire))
		{
			gg_hier_skips++;
			return;
		}

		wi::jobsystem::Execute(topdown_hierarchy_workload, [&](wi::jobsystem::JobArgs args) {
			for (auto& x : topdown_hierarchy)
			{
				x.second.clear();
			}
			for (size_t i = 0; i < hierarchy.GetCount(); ++i)
			{
				const HierarchyComponent& hier = hierarchy[i];
				Entity entity = hierarchy.GetEntity(i);
				topdown_hierarchy[hier.parentID].push_back(entity);
			}

			// GGMAX 1.36: collect the subtree ROOTS for the subtree-parallel hierarchy update —
			// entries whose parent is INVALID or is not itself a hierarchy entry (so the stock
			// ancestor walk would have stopped at that parent).
			// 1.36b: record the mutation stamp FIRST (acquire) — if a mutation lands while this
			// job runs, the stamp comparison at consume time fails and the stock path runs.
			gg_hier_snapshot_mutation = gg_hier_mutation_counter.load(std::memory_order_acquire);
			gg_hier_roots.clear();
			for (size_t i = 0; i < hierarchy.GetCount(); ++i)
			{
				const HierarchyComponent& hier = hierarchy[i];
				if (hier.parentID == INVALID_ENTITY || !hierarchy.Contains(hier.parentID))
				{
					GGHierRoot& root = gg_hier_roots.emplace_back();
					root.entity = hierarchy.GetEntity(i);
					root.parent = hier.parentID;
				}
			}
			gg_hier_snapshot_count = hierarchy.GetCount(); // GGMAX 1.36 (review F9/F11)
			// GGMAX 3.14: this snapshot is now current FOR THIS SCENE.
			gg_hier_snapshot_scene = this;
			gg_hier_snapshot_valid = true;
			gg_hier_rebuilds++;
		});
	}
	void Scene::WaitBuildTopDownHierarchy() const
	{
		wi::jobsystem::Wait(topdown_hierarchy_workload);
	}
	void Scene::RefreshHierarchyTopdownFromParent(wi::ecs::Entity entity)
	{
		auto it = topdown_hierarchy.find(entity);
		if (it == topdown_hierarchy.end())
			return;
		const TransformComponent* parent_transform = transforms.GetComponent(entity);
		for (Entity child : it->second)
		{
			TransformComponent* child_transform = transforms.GetComponent(child);
			if (child_transform != nullptr && parent_transform != nullptr)
			{
				child_transform->UpdateTransform_Parented(*parent_transform);
			}
			RefreshHierarchyTopdownFromParent(child);
		}
	}

	void Scene::CountCPUandGPUColliders()
	{
		// Note: the collider arrays must be consistent across frames, so can't be counted with multiple threads, this is why it's separated from collider updating
		collider_count_cpu = 0;
		collider_count_gpu = 0;
		for (size_t i = 0; i < colliders.GetCount(); ++i)
		{
			ColliderComponent& collider = colliders[i];
			if (collider.IsCPUEnabled())
			{
				collider.cpu_index = collider_count_cpu;
				collider_count_cpu++;
			}
			if (collider.IsGPUEnabled())
			{
				collider.gpu_index = collider_count_gpu;
				collider_count_gpu++;
			}
		}
	}

	void Scene::ScanAnimationDependencies()
	{
		if (animations.GetCount() == 0)
		{
			animation_queue_count = 0;
			return;
		}

		animation_queues.reserve(animations.GetCount());
		animation_queue_count = 0;

		wi::jobsystem::Execute(animation_dependency_scan_workload, [&](wi::jobsystem::JobArgs args) {
			auto range = wi::profiler::BeginRangeCPU("Animation Dependencies");
			for (size_t i = 0; i < animations.GetCount(); ++i)
			{
				AnimationComponent& animationA = animations[i];
				if (gg_anim_stopped_and_settled(animationA)) // GGMAX BR-0025: same gate as RunAnimationUpdateSystem
				{
					continue;
				}
				// GGMAX BR-0025 review 11-13: RunAnimationUpdateSystem also skips a stopped PRIMARY animation whose timer is 0
				// (Stop() = timer 0) before anything else - so one Stop()ped while its blend was unsettled (amount < 0.999:
				// an NPC killed within ~2 s of a transition, a Lua StopAnimation) passed the gate above and was queued as its
				// own job every frame, for ever, only to be skipped there. Skip it here too (secondaries read their primary's
				// timer in the update loop, so they keep the old rule).
				if (gg_anim_scan_skip_t0 && animationA.useprimaryanimtimer == 0 && !animationA.IsPlaying() && animationA.timer == 0.0f && animationA.updateonce == false)
				{
					continue;
				}
				bool dependency = false;
				/* GGMAX - assume no dependencies
				for (size_t queue_index = 0; queue_index < animation_queue_count; ++queue_index)
				{
					AnimationQueue& queue = animation_queues[queue_index];
					for (auto& channelA : animationA.channels)
					{
						if (dependency)
						{
							// If dependency has been found, record all other entities in this animation too:
							queue.entities.insert(channelA.target);
						}
						else if (queue.entities.find(channelA.target) != queue.entities.end())
						{
							// If two animations target the same entity, they have a dependency and need to be executed in order:
							dependency = true;
							queue.animations.push_back(&animationA);
						}
					}
					if (dependency) break;
				}
				*/
				if (!dependency)
				{
					// No dependency, it can be executed on a separate queue (thread)
					if (animation_queues.size() <= animation_queue_count)
					{
						animation_queues.resize(animation_queue_count + 1);
					}
					AnimationQueue& queue = animation_queues[animation_queue_count];
					queue.animations.clear();
					queue.animations.push_back(&animationA);
					// GGMAX 1.34: queue.entities bookkeeping removed — its ONLY reader was the
					// dependency check above, which the earlier "assume no dependencies" delta
					// commented out. The clear + per-channel hash-set inserts were ~10-25k
					// write-only ops per frame at 122 playing animations (~0.8ms of the
					// "Animation Dependencies" range). Restore together with that block if
					// dependencies ever come back.
					animation_queue_count++;
				}
			}
			wi::profiler::EndRange(range);
		});

		// We don't wait for this job here, it will be waited just before animation update
	}

	void Scene::ScanSpringDependencies()
	{
		wi::jobsystem::Execute(spring_dependency_scan_workload, [this](wi::jobsystem::JobArgs args){
			auto range = wi::profiler::BeginRangeCPU("Spring Dependencies");
			spring_queues.clear();
			// First, reset all spring temp state:
			for (size_t i = 0; i < springs.GetCount(); ++i)
			{
				SpringComponent& spring = springs[i];
				spring.children.clear();
				spring.entity = INVALID_ENTITY;
				spring.transform = nullptr;
				spring.parent_transform = nullptr;
			}
			// Then determine dependencies and set temp values:
			for (size_t i = 0; i < springs.GetCount(); ++i)
			{
				SpringComponent& spring = springs[i];
				if (spring.IsDisabled())
					continue;
				Entity entity = springs.GetEntity(i);
				TransformComponent* transform = transforms.GetComponent(entity);
				if (transform == nullptr)
					continue;
				spring.entity = entity;
				spring.transform = transform;
				const HierarchyComponent* hier = hierarchy.GetComponent(entity);
				if (hier == nullptr)
				{
					// This is a root spring
					spring_queues.push_back(&spring);
				}
				else
				{
					spring.parent_transform = transforms.GetComponent(hier->parentID);
					SpringComponent* parent = springs.GetComponent(hier->parentID);
					if (parent == nullptr)
					{
						// This is a root spring
						spring_queues.push_back(&spring);
					}
					else
					{
						// This has a parent
						parent->children.push_back(&spring);
					}
				}
			}
			wi::profiler::EndRange(range);
		});

		// We don't wait for this job here, it will be waited just before spring update
	}
	void Scene::UpdateSpringsTopDownRecursive(SpringComponent* parent_spring, SpringComponent& spring)
	{
		Entity entity = spring.entity;
		TransformComponent& transform = *spring.transform;

		const bool resetting = spring.IsResetting();
		if (resetting)
		{
			spring.Reset(false); // no longer resetting in next frame

			// Note: the spring resetting of axes works on the rest pose (T-pose), not the current pose!
			//	But the current pose is applied immediately to avoid jumping on creation when current pose is different from rest pose

			XMMATRIX parentMatrix_rest = XMMatrixIdentity();
			{
				const HierarchyComponent* hier = hierarchy.GetComponent(entity);
				if (hier != nullptr)
				{
					parentMatrix_rest = GetRestPose(hier->parentID);
				}
			}
			XMMATRIX parentMatrix_rest_inverse = XMMatrixInverse(nullptr, parentMatrix_rest);

			XMVECTOR position_root_rest = GetRestPose(entity).r[3];
			XMVECTOR tail = position_root_rest + XMVectorSet(0, 1, 0, 0);

			XMVECTOR position_root_currentpose = ComputeEntityMatrixRecursive(entity).r[3];
			XMVECTOR tail_currentpose = position_root_currentpose + XMVectorSet(0, 1, 0, 0);
			XMMATRIX parentMatrix_currentpose = ComputeParentMatrixRecursive(entity);

			// Search for child to find the rest pose tail position:
			bool child_found = false;
			for (size_t j = 0; j < hierarchy.GetCount(); ++j)
			{
				const HierarchyComponent& hier = hierarchy[j];
				Entity child = hierarchy.GetEntity(j);
				if (hier.parentID == entity && transforms.Contains(child))
				{
					tail = GetRestPose(child).r[3];
					tail_currentpose = ComputeEntityMatrixRecursive(child).r[3];
					child_found = true;
					break;
				}
			}
			if (!child_found)
			{
				// No child, try to guess tail position compared to parent:
				const XMVECTOR parent_pos_rest = parentMatrix_rest.r[3];
				const XMVECTOR ab_rest = position_root_rest - parent_pos_rest;
				tail = position_root_rest + ab_rest;

				const XMVECTOR parent_pos_currentpose = parentMatrix_currentpose.r[3];
				const XMVECTOR ab_currentpose = position_root_currentpose - parent_pos_currentpose;
				tail_currentpose = position_root_currentpose + ab_currentpose;
			}

			XMVECTOR axis = tail - position_root_rest;
			axis = XMVector3TransformNormal(axis, parentMatrix_rest_inverse);
			XMStoreFloat3(&spring.boneAxis, axis);
			XMStoreFloat3(&spring.currentTail, tail_currentpose);
			spring.prevTail = spring.currentTail;
		}

		XMMATRIX parentWorldMatrix = XMMatrixIdentity();
		if (spring.parent_transform != nullptr)
		{
			transform.UpdateTransform_Parented(*spring.parent_transform);
			parentWorldMatrix = XMLoadFloat4x4(&spring.parent_transform->world);
		}

		XMVECTOR position_root = transform.GetPositionV();

		// fixup spring locations by snapping position to parent's tail:
		//	(This is done after resetting code intentionally)
		if (parent_spring != nullptr)
		{
			position_root = XMLoadFloat3(&parent_spring->currentTail);
		}

		XMVECTOR boneAxis = XMLoadFloat3(&spring.boneAxis);
		boneAxis = XMVector3TransformNormal(boneAxis, parentWorldMatrix);

		const float boneLength = XMVectorGetX(XMVector3Length(boneAxis));
		boneAxis /= boneLength;
		const float dragForce = spring.dragForce;
		const float stiffnessForce = spring.stiffnessForce;
		const XMVECTOR gravityDir = XMLoadFloat3(&spring.gravityDir);
		const float gravityPower = spring.gravityPower;

		const XMVECTOR tail_current = XMLoadFloat3(&spring.currentTail);
		const XMVECTOR tail_prev = XMLoadFloat3(&spring.prevTail);

		XMVECTOR inertia = (tail_current - tail_prev) * (1 - dragForce);
		XMVECTOR stiffness = boneAxis * stiffnessForce;
		XMVECTOR external = XMVectorZero();

		if (spring.windForce > 0)
		{
			const XMVECTOR windDir = XMLoadFloat3(&weather.windDirection);
			external += std::sin(time * weather.windSpeed + XMVectorGetX(XMVector3Dot(tail_current, windDir))) * windDir * spring.windForce;
		}
		if (spring.IsGravityEnabled())
		{
			external += gravityDir * gravityPower;
		}

		XMVECTOR tail_next = tail_current + inertia + dt * (stiffness + external);
		XMVECTOR to_tail = XMVector3Normalize(tail_next - position_root);

		// Limit offset to keep distance from parent:
		tail_next = position_root + to_tail * boneLength;

#if 1
		// Collider checks:
		//	apply scaling to radius:
		XMFLOAT3 scale = transform.GetScale();
		const float hitRadius = spring.hitRadius * std::max(scale.x, std::max(scale.y, scale.z));
		wi::primitive::Sphere tail_sphere;
		XMStoreFloat3(&tail_sphere.center, tail_next);
		tail_sphere.radius = hitRadius;

		if (colliders_cpu != nullptr && collider_bvh.IsValid())
		{
			collider_bvh.Intersects(tail_sphere, 0, [&](uint32_t collider_index) {
				if (colliders.GetCount() <= collider_index)
					return;
				const ColliderComponent& collider = colliders_cpu[collider_index];

				float dist = 0;
				XMFLOAT3 direction = {};
				switch (collider.shape)
				{
				default:
				case ColliderComponent::Shape::Sphere:
					tail_sphere.intersects(collider.sphere, dist, direction);
					break;
				case ColliderComponent::Shape::Capsule:
					tail_sphere.intersects(collider.capsule, dist, direction);
					break;
				case ColliderComponent::Shape::Plane:
					tail_sphere.intersects(collider.plane, dist, direction);
					break;
				}

				if (dist < 0)
				{
					tail_next = tail_next - XMLoadFloat3(&direction) * dist;
					to_tail = XMVector3Normalize(tail_next - position_root);

					// Limit offset to keep distance from parent:
					tail_next = position_root + to_tail * boneLength;

					XMStoreFloat3(&tail_sphere.center, tail_next);
					tail_sphere.radius = hitRadius;
				}
				});
		}
#endif

		XMStoreFloat3(&spring.prevTail, tail_current);
		XMStoreFloat3(&spring.currentTail, tail_next);

		// Rotate to face tail position:
		const XMVECTOR axis = XMVector3Normalize(XMVector3Cross(boneAxis, to_tail));
		const float angle = XMScalarACos(XMVectorGetX(XMVector3Dot(boneAxis, to_tail)));
		const XMVECTOR Q = XMQuaternionNormalize(XMQuaternionRotationNormal(axis, angle));

		// Modify world matrix:
		XMMATRIX M = XMLoadFloat4x4(&transform.world);
		XMVECTOR S, R, T;
		XMMatrixDecompose(&S, &R, &T, M);

		T = position_root;
		R = XMQuaternionMultiply(R, Q);
		R = XMQuaternionNormalize(R);

		M = XMMatrixScalingFromVector(S) * XMMatrixRotationQuaternion(R) * XMMatrixTranslationFromVector(T);

		XMStoreFloat4x4(&transform.world, M);

#if 0
		// Debug axis:
		static wi::SpinLock dbglocker;
		wi::renderer::RenderableLine line;
		line.color_start = line.color_end = XMFLOAT4(1, 1, 0, 1);
		XMStoreFloat3(&line.start, position_root);
		line.end = spring.currentTail;
		dbglocker.lock();
		wi::renderer::DrawLine(line);
		dbglocker.unlock();
#endif

		for (SpringComponent* child : spring.children)
		{
			UpdateSpringsTopDownRecursive(&spring, *child);
		}
	}

	void Scene::FixupNans()
	{
		for (uint32_t i = 0; i < transforms.GetCount(); ++i)
		{
			TransformComponent& transform = transforms[i];
			if (
				std::isnan(transform.scale_local.x) || std::isnan(transform.scale_local.y) || std::isnan(transform.scale_local.z) ||
				std::isnan(transform.translation_local.x) || std::isnan(transform.translation_local.y) || std::isnan(transform.translation_local.z) ||
				std::isnan(transform.rotation_local.x) || std::isnan(transform.rotation_local.y) || std::isnan(transform.rotation_local.z) || std::isnan(transform.rotation_local.w)
				)
			{
				Entity entity = transforms.GetEntity(i);
				if (names.Contains(entity))
				{
					NameComponent* namecomponent = names.GetComponent(entity);
					namecomponent->name += "_nanfix";
				}
				else
				{
					names.Create(entity).name += "_nanfix";
				}
				wilog_warning("NAN was detected in transform, it will be cleared and name will be postfixed with _nanfix! Entity ID: %llu , name = %s", (unsigned long long)entity, names.GetComponent(entity)->name.c_str());
				transform.ClearTransform();
			}
		}
	}

	void Scene::DeleteDuplicateColliders()
	{
		int cnt = 0;
		for (uint32_t i = 0; i < colliders.GetCount(); ++i)
		{
			const ColliderComponent& colliderA = colliders[i];
			for (uint32_t j = i + 1; j < colliders.GetCount();)
			{
				const ColliderComponent& colliderB = colliders[j];
				if (std::memcmp(&colliderA, &colliderB, sizeof(ColliderComponent)) == 0)
				{
					cnt++;
					colliders.Remove(colliders.GetEntity(j));
				}
				else
				{
					++j;
				}
			}
		}
		wilog("DeleteDuplicateColliders: removed %d duplicate colliders", cnt);
	}

	void Scene::UpdateHumanoidFacings()
	{
		// A contrived way of determining default facing and knee bending directions for humanoids:
		//	This can be slow, so it is computed only once for each, if these values are 0
		for (size_t i = 0; i < humanoids.GetCount(); ++i)
		{
			HumanoidComponent& humanoid = humanoids[i];
			Entity humanoidEntity = humanoids.GetEntity(i);
			if (humanoid.default_facing == 0)
			{
				Entity left_shoulder = humanoid.bones[(size_t)HumanoidComponent::HumanoidBone::LeftUpperArm];
				Entity right_shoulder = humanoid.bones[(size_t)HumanoidComponent::HumanoidBone::RightUpperArm];
				XMVECTOR left_shoulder_pos = GetRestPose(left_shoulder).r[3];
				XMVECTOR right_shoulder_pos = GetRestPose(right_shoulder).r[3];
				const TransformComponent* transform = transforms.GetComponent(humanoidEntity);
				if (transform != nullptr)
				{
					XMVECTOR S = transform->GetScaleV();
					left_shoulder_pos *= S;
					right_shoulder_pos *= S;
				}
				if (XMVectorGetX(right_shoulder_pos) < XMVectorGetX(left_shoulder_pos))
				{
					humanoid.default_facing = -1;
				}
				else
				{
					humanoid.default_facing = 1;
				}
			}
			if (humanoid.knee_bending == 0)
			{
				humanoid.knee_bending = humanoid.default_facing;
				Entity left_leg = humanoid.bones[(size_t)HumanoidComponent::HumanoidBone::LeftUpperLeg];
				const TransformComponent* transform = transforms.GetComponent(left_leg);
				if (transform != nullptr)
				{
					XMFLOAT3 roll_pitch_yaw = wi::math::QuaternionToRollPitchYaw(transform->rotation_local);
					humanoid.knee_bending *= (roll_pitch_yaw.y / XM_PI * 180.0f) < 0 ? -1 : 1; // MIXAMO fix!
				}
			}
		}
	}
}
