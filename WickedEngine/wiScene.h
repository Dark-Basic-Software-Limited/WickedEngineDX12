#pragma once
#include "CommonInclude.h"
#include "wiJobSystem.h"
#include "wiSpinLock.h"
#include "wiGPUBVH.h"
#include "wiSprite.h"
#include "wiSpriteFont.h"
#include "wiMath.h"
#include "wiECS.h"
#include "wiScene_Components.h"
#include "wiEmittedParticle.h"
#include "wiHairParticle.h"
#include "wiTerrain.h"
#include "wiBVH.h"
#include "wiUnorderedSet.h"
#include "wiVoxelGrid.h"
#include "wiPathQuery.h"

#include <string>
#include <memory>

namespace wi::scene
{

	// GGMAX 3.25: Reduction Scale (the slider under "Lower Animation & LUA Speed"). Defined in
	// wiScene.cpp - see the long note there for the specification and why the phase key is the
	// object index. Declared here because wiRenderer.cpp needs the same period rule to decide
	// which skinning dispatches it can skip.
	// Distance under which animation is NEVER skipped, in world units (GG inches).
	//
	// ★ This does DOUBLE DUTY and that is deliberate: it is both the cutoff and the pro-rata
	// reference in gg_anim_reduction_period, so the spec reads "scale/10 frames skipped AT this
	// distance, growing pro-rata beyond it". Moving it therefore does not just push the cutoff
	// out - it stretches the whole curve by the same factor, which is what makes it a single
	// honest knob instead of two that can disagree.
	//
	// 500 -> 1000 (Lee, 2026-08-27): "I still see strangeness as characters run towards me".
	// The reduction holds the POSE while the object's transform keeps moving at full rate, so a
	// running character skates - limbs held, body translating - and that reads far worse on
	// something closing on you head-on than on the same character crossing at distance. Doubling
	// this both stops any reduction inside 1000 units and halves the skip everywhere beyond it.
	static constexpr float GG_ANIM_REDUCTION_NEAR_DIST = 1000.0f;

	// GGMAX 3.28: how many of the most recent frames must ALL read occluded before an object
	// is culled, as a bitmask. Stock Wicked tested the whole 32-bit history, which cannot be
	// satisfied while the camera turns - see the long note at OcclusionResult::IsOccluded().
	// Default 8 frames: comfortably longer than the query latency (BufferCount frames behind)
	// while still short enough to engage during camera motion.
	extern uint32_t gg_occlusion_history_mask;
	// GGMAX BR-0046: Occlusion Margin. An occlusion query result arrives BufferCount frames after
	// the box was drawn, so an object revealed by a sideways camera move stays culled for that
	// long - a one-frame gap where a wall behind a column should be. A margin > 0 widens each
	// query box by this fraction of its distance from the camera (a fixed angle on screen), so
	// the box peeks out from behind the occluder before the object itself does. 0 = stock.
	extern float gg_occlusion_margin;
	// GGMAX BR-0046 instrument: objects culled by occlusion in a frame whose OWN query from that
	// frame later read visible ("pops" - hidden while visible; with a margin this is an upper
	// bound, since a widened box is visible whenever the object is), and occlusion culls made.
	extern std::atomic<uint32_t> gg_occlusion_pops;
	extern std::atomic<uint32_t> gg_occlusion_culls;
	extern bool gg_occlusion_instrument;   // counters above run only once the harness has asked for them
	// GGMAX BR-0056: Occlusion Second Chance. The late query result (above) leaves an object uncovered by a
	// sideways move culled for a frame or more, and no margin can lead a NEAR occluder's edge. With this on,
	// every object culled by occlusion that has a query this frame is drawn again, PREDICATED on that query
	// (taken against this frame's depth pre-pass): first into the pre-pass (depth + primitive ID, so the
	// DEPTHREADEQUAL main pass, SSAO and velocity see it), then into the main pass. The GPU skips it when the
	// query found no visible pixel. Only on the merged prepass+occlusion list (gg_render_merge_lists, default).
	extern bool gg_occlusion_second_chance;
	// GGMAX BR-0056: No-Occlusion Radius (world units, 0 = off). An object whose bounding box comes within this
	// distance of the camera is never occlusion culled (and asks for no query).
	extern float gg_occlusion_near_radius;
	// GGMAX BR-0056 instruments: objects queued for a second-chance draw (per pass, CPU side), objects kept by
	// the near radius - counted only while gg_occlusion_instrument is on. gg_occlusion_force_all = test only:
	// every object that takes an occlusion query reads occluded (the positive control - with Second Chance the frame
	// must still be complete; set in the visibility job, wiRenderer.cpp).
	extern std::atomic<uint32_t> gg_occlusion_second_chance_draws;
	extern std::atomic<uint32_t> gg_occlusion_near_kept;
	extern bool gg_occlusion_force_all;
	// GGMAX BR-0056 test only: second-chance draws predicated the WRONG way round (drawn when the query found nothing) -
	// proves the GPU honours each object's predicate (a visible object must then vanish).
	extern bool gg_occlusion_sc_invert_test;
	extern std::atomic<uint32_t> gg_anim_reduction_scale;   // 0 or 1 = off, else 2..100
	// Per-armature update decision for the current frame, indexed by armature index. Filled by
	// RunAnimationUpdateSystem, read by the skinning dispatch. Empty = Reduction Scale is off.
	extern wi::vector<uint8_t> gg_anim_armature_update;
	extern uint32_t gg_anim_armatures_skipped;
	extern uint32_t gg_anim_forced_first_pose;
	// GGMAX 3.93: how many PIVOT GROUPS the prologue decided this frame, and the largest.
	// 280 armatures collapse to ~94 groups on testpro2level. ★ If content ever breaks the
	// premise that a character's parts share a pivot, this climbs toward the armature count -
	// which is the wobbly head showing up as a NUMBER instead of a photograph.
	extern uint32_t gg_anim_groups;
	extern uint32_t gg_anim_group_largest;
	// Seconds of full-rate animation still owed after a level load / test-game entry; while it is
	// above zero nothing is held. The GAME counts it down, because it owns the frame delta.
	extern float gg_anim_reduction_grace;
	extern float gg_anim_reduction_grace_seconds;
	extern uint32_t gg_anim_reduction_resets;
	// Clears the "posed at least once" set. The game calls this on every level load: an armature
	// carried over from a previous level would otherwise be eligible for holding before it has
	// been posed in the new one, which is the whole defect this guards against.
	void gg_ResetAnimReduction();
	extern uint32_t gg_anim_reduction_skipped;              // diagnostic
	uint32_t gg_anim_reduction_period(float distance, uint32_t scale);

	// GGMAX 2.60 diagnostic: MergeFastInternal cost attribution (see wiScene.cpp)
	struct GGMergeProfEntry { char name[48]; uint64_t us; };
	extern uint64_t gg_mergeprof_total_us;
	extern uint64_t gg_mergeprof_calls;
	extern uint64_t gg_mergeprof_max_us;
	extern GGMergeProfEntry gg_mergeprof_entries[24];
	extern int gg_mergeprof_entry_count;

	// GGMAX 1.81: Scene::Update caller tracer readout (recorded in wiScene.cpp). Returns how
	// many records were written, oldest first. Symbolized game-side by harness DUMP_SCENEUPDATE.
	unsigned int GG_GetSceneUpdateCalls(const void** out_ret, const void** out_scene,
		unsigned long long* out_frame, float* out_dt, unsigned int max_out);

	// GGMAX 1.85: hair-entity destruction tracer. Merged grass creates 9 hair entities and the
	// scene ends up with none, with the grass code's own teardown provably innocent. Records the
	// caller of every Entity_Remove that takes a live hair component; reason 0 = removed directly,
	// 1 = pulled down as a recursive child (out_parent then names the parent). out_clearcount is
	// separate because Scene::Clear wipes components without going through Entity_Remove at all.
	unsigned int GG_GetHairKills(const void** out_ret, unsigned int* out_entity, unsigned int* out_parent,
		unsigned int* out_reason, unsigned int* out_clearcount, unsigned int max_out);

	extern uint32_t gg_occlusion_query_interval; // GGMAX 3.185: see OcclusionResult::gg_seen, 1 = a query every frame
	// GGMAX 3.185: the object shader writes its texture streaming requests every Nth frame; the buffer keeps them in between. 1 = every frame
	extern uint32_t gg_texture_feedback_interval;
	extern bool gg_ocean_wets_surfaces; // GGMAX 3.185: false = only rain makes wetmaps (GameGuru's Wet Surfaces tick box)
	struct Scene
	{
		virtual ~Scene() = default;

		wi::ecs::ComponentLibrary componentLibrary;

		wi::ecs::ComponentManager<NameComponent>& names = componentLibrary.Register<NameComponent>("wi::scene::Scene::names");
		wi::ecs::ComponentManager<LayerComponent>& layers = componentLibrary.Register<LayerComponent>("wi::scene::Scene::layers");
		wi::ecs::ComponentManager<TransformComponent>& transforms = componentLibrary.Register<TransformComponent>("wi::scene::Scene::transforms");
		wi::ecs::ComponentManager<HierarchyComponent>& hierarchy = componentLibrary.Register<HierarchyComponent>("wi::scene::Scene::hierarchy");
		wi::ecs::ComponentManager<MaterialComponent>& materials = componentLibrary.Register<MaterialComponent>("wi::scene::Scene::materials", 11); // version = 11
		wi::ecs::ComponentManager<MeshComponent>& meshes = componentLibrary.Register<MeshComponent>("wi::scene::Scene::meshes", 4); // version = 4
		wi::ecs::ComponentManager<ImpostorComponent>& impostors = componentLibrary.Register<ImpostorComponent>("wi::scene::Scene::impostors");
		wi::ecs::ComponentManager<ObjectComponent>& objects = componentLibrary.Register<ObjectComponent>("wi::scene::Scene::objects", 4); // version = 4
		wi::ecs::ComponentManager<RigidBodyPhysicsComponent>& rigidbodies = componentLibrary.Register<RigidBodyPhysicsComponent>("wi::scene::Scene::rigidbodies", 6); // version = 6
		wi::ecs::ComponentManager<SoftBodyPhysicsComponent>& softbodies = componentLibrary.Register<SoftBodyPhysicsComponent>("wi::scene::Scene::softbodies", 3); // version = 3
		wi::ecs::ComponentManager<ArmatureComponent>& armatures = componentLibrary.Register<ArmatureComponent>("wi::scene::Scene::armatures");
		wi::ecs::ComponentManager<LightComponent>& lights = componentLibrary.Register<LightComponent>("wi::scene::Scene::lights", 5); // version = 5
		wi::ecs::ComponentManager<CameraComponent>& cameras = componentLibrary.Register<CameraComponent>("wi::scene::Scene::cameras", 2); // version = 2
		wi::ecs::ComponentManager<EnvironmentProbeComponent>& probes = componentLibrary.Register<EnvironmentProbeComponent>("wi::scene::Scene::probes", 2); // version = 2
		wi::ecs::ComponentManager<ForceFieldComponent>& forces = componentLibrary.Register<ForceFieldComponent>("wi::scene::Scene::forces", 1); // version = 1
		wi::ecs::ComponentManager<DecalComponent>& decals = componentLibrary.Register<DecalComponent>("wi::scene::Scene::decals", 1); // version = 1
		wi::ecs::ComponentManager<AnimationComponent>& animations = componentLibrary.Register<AnimationComponent>("wi::scene::Scene::animations", 2); // version = 2
		wi::ecs::ComponentManager<AnimationDataComponent>& animation_datas = componentLibrary.Register<AnimationDataComponent>("wi::scene::Scene::animation_datas");
		// GGMAX 2.01: bumped 2 -> 4. Version 4 adds the GameGuru WPE emitter extensions to
		// EmittedParticleSystem::Serialize, without which Entity_Duplicate() produced clones
		// with burst_amount = 0 (i.e. clones that emit nothing). Older scenes store 2 and are
		// read exactly as before.
		// 3 IS DELIBERATELY SKIPPED: upstream Wicked has already taken emitter version 3 for
		// its burst_on_create field, which this clone does not carry. Reusing 3 would make a
		// future upstream pull silently misread whichever of the two wrote the file.
		wi::ecs::ComponentManager<EmittedParticleSystem>& emitters = componentLibrary.Register<EmittedParticleSystem>("wi::scene::Scene::emitters", 4); // version = 4
		wi::ecs::ComponentManager<HairParticleSystem>& hairs = componentLibrary.Register<HairParticleSystem>("wi::scene::Scene::hairs", 3); // version = 3
		wi::ecs::ComponentManager<WeatherComponent>& weathers = componentLibrary.Register<WeatherComponent>("wi::scene::Scene::weathers", 6); // version = 6
		wi::ecs::ComponentManager<SoundComponent>& sounds = componentLibrary.Register<SoundComponent>("wi::scene::Scene::sounds", 1); // version = 1
		wi::ecs::ComponentManager<VideoComponent>& videos = componentLibrary.Register<VideoComponent>("wi::scene::Scene::videos", 1); // version = 1
		wi::ecs::ComponentManager<InverseKinematicsComponent>& inverse_kinematics = componentLibrary.Register<InverseKinematicsComponent>("wi::scene::Scene::inverse_kinematics");
		wi::ecs::ComponentManager<SpringComponent>& springs = componentLibrary.Register<SpringComponent>("wi::scene::Scene::springs", 1); // version = 1
		wi::ecs::ComponentManager<ColliderComponent>& colliders = componentLibrary.Register<ColliderComponent>("wi::scene::Scene::colliders", 2); // version = 2
		wi::ecs::ComponentManager<ScriptComponent>& scripts = componentLibrary.Register<ScriptComponent>("wi::scene::Scene::scripts");
		wi::ecs::ComponentManager<ExpressionComponent>& expressions = componentLibrary.Register<ExpressionComponent>("wi::scene::Scene::expressions");
		wi::ecs::ComponentManager<HumanoidComponent>& humanoids = componentLibrary.Register<HumanoidComponent>("wi::scene::Scene::humanoids", 3); // version = 3
		wi::ecs::ComponentManager<wi::terrain::Terrain>& terrains = componentLibrary.Register<wi::terrain::Terrain>("wi::scene::Scene::terrains", 6); // version = 6
		wi::ecs::ComponentManager<wi::Sprite>& sprites = componentLibrary.Register<wi::Sprite>("wi::scene::Scene::sprites", 2); // version = 2
		wi::ecs::ComponentManager<wi::SpriteFont>& fonts = componentLibrary.Register<wi::SpriteFont>("wi::scene::Scene::fonts");
		wi::ecs::ComponentManager<wi::VoxelGrid>& voxel_grids = componentLibrary.Register<wi::VoxelGrid>("wi::scene::Scene::voxel_grids");
		wi::ecs::ComponentManager<MetadataComponent>& metadatas = componentLibrary.Register<MetadataComponent>("wi::scene::Scene::metadatas");
		wi::ecs::ComponentManager<CharacterComponent>& characters = componentLibrary.Register<CharacterComponent>("wi::scene::Scene::characters");
		wi::ecs::ComponentManager<PhysicsConstraintComponent>& constraints = componentLibrary.Register<PhysicsConstraintComponent>("wi::scene::Scene::constraints", 6); // version = 6
		wi::ecs::ComponentManager<SplineComponent>& splines = componentLibrary.Register<SplineComponent>("wi::scene::Scene::splines", 2); // version = 2

		// Non-serialized attributes:
		float dt = 0;
		enum FLAGS
		{
			EMPTY = 0,
		};
		uint32_t flags = EMPTY;

		float time = 0;
		CameraComponent camera; // for LOD and 3D sound update
		std::shared_ptr<void> physics_scene;
		wi::SpinLock locker;
		wi::primitive::AABB bounds;
		wi::vector<wi::primitive::AABB> parallel_bounds;
		WeatherComponent weather;
		wi::graphics::RaytracingAccelerationStructure TLAS;
		wi::graphics::GPUBuffer TLAS_instancesUpload[wi::graphics::GraphicsDevice::GetBufferCount()];
		void* TLAS_instancesMapped = nullptr;
		wi::GPUBVH BVH; // this is for non-hardware accelerated raytracing
		mutable bool acceleration_structure_update_requested = false;
		void SetAccelerationStructureUpdateRequested(bool value = true) { acceleration_structure_update_requested = value; }
		bool IsAccelerationStructureUpdateRequested() const { return acceleration_structure_update_requested; }
		bool IsLightmapUpdateRequested() const { return lightmap_request_allocator.load() > 0; }
		wi::Archive optimized_instatiation_data;
		wi::vector<wi::primitive::Capsule> character_capsules;
		wi::vector<wi::primitive::Sphere> character_dedicated_shadows;
		wi::unordered_map<wi::ecs::Entity, wi::vector<wi::ecs::Entity>> topdown_hierarchy; // managed by BuildTopDownHierarchy() in every Update(), allows parent->children traversal
		wi::jobsystem::context topdown_hierarchy_workload;

		// GGMAX 1.36: subtree-parallel hierarchy update. Built inside the topdown workload each
		//	frame: the ROOT entries (hierarchy entries whose parent is INVALID or not itself a
		//	hierarchy entry). RunHierarchyUpdateSystem dispatches one job per root; each job walks
		//	its own subtree depth-first via topdown_hierarchy, CARRYING the accumulated world
		//	matrix and layer mask down the chain — one local-matrix build + one multiply per
		//	entity, no cross-job dependencies, no barriers. Replaces the stock O(N x depth)
		//	per-entity ancestor chain rebuild (~17k bone entries x depth 8-15 per frame).
		struct GGHierRoot
		{
			wi::ecs::Entity entity = wi::ecs::INVALID_ENTITY;
			wi::ecs::Entity parent = wi::ecs::INVALID_ENTITY; // root's parent (not a hierarchy entry itself; may be INVALID)
		};
		wi::vector<GGHierRoot> gg_hier_roots;
		// GGMAX 1.36 (review F9/F11): hierarchy count at snapshot-build time. The fast subtree
		// path only runs when this matches the LIVE count — otherwise (snapshot never built for
		// this scene e.g. Scene::Instantiate temp scenes / standalone Lua scenes, or hierarchy
		// mutated mid-frame e.g. ragdoll attach/detach) the stock chain walk runs instead.
		size_t gg_hier_snapshot_count = ~0ull;
		// GGMAX 1.36b: TRUE mutation stamp — the count compare alone has a hole: a same-frame
		// attach+detach keeps the count EQUAL while the snapshot is stale, and a freshly attached
		// entity then renders one frame without its parent transform (visible flash; probability
		// scales with streaming churn rate — the intermittent load-window flicker). Every
		// hierarchy mutation site bumps this; the snapshot records it at build time and the fast
		// path requires BOTH stamp and count to match. Atomic: physics can Attach/Detach from jobs.
		std::atomic<uint32_t> gg_hier_mutation_counter{ 0 };
		uint32_t gg_hier_snapshot_mutation = ~0u;
		uint32_t cpu_gpu_mapped_resource_index = 0;

		// AABB culling streams:
		wi::vector<wi::primitive::AABB> aabb_objects;
		wi::vector<wi::primitive::AABB> aabb_lights;
		wi::vector<wi::primitive::AABB> aabb_probes;
		wi::vector<wi::primitive::AABB> aabb_decals;
		wi::vector<wi::primitive::AABB> aabb_fonts;

		// Separate stream of world matrices:
		wi::vector<XMFLOAT4X4> matrix_objects;
		wi::vector<XMFLOAT4X4> matrix_objects_prev;

		// Shader visible scene parameters:
		ShaderScene shaderscene;

		// Instances for bindless visiblity indexing:
		//	contains in order:
		//		1) objects
		//		2) hair particles
		//		3) emitted particles
		//		4) impostors
		wi::graphics::GPUBuffer instanceUploadBuffer[wi::graphics::GraphicsDevice::GetBufferCount()];
		ShaderMeshInstance* instanceArrayMapped = nullptr;
		size_t instanceArraySize = 0;
		wi::graphics::GPUBuffer instanceBuffer;

		// GGMAX 3.185: DELTA UPLOAD. instanceArrayMapped / materialArrayMapped point at `cpu`, ordinary memory, when there is a separate
		// GPU buffer; the renderer (GG_DeltaUpload) compares it with `sent`, what the GPU buffer holds, and copies only the blocks that
		// differ. Before, every instance (256 bytes) and material (384) went over the bus every frame: 0.5 ms on a RX 6500 XT.
		struct GGDeltaUpload
		{
			wi::vector<uint8_t> cpu;
			wi::vector<uint8_t> sent;
			const void* target = nullptr;	// the GPU buffer `sent` describes
			uint32_t refresh = 0;			// rolling refresh cursor
		};
		mutable GGDeltaUpload gg_delta_instances;
		mutable GGDeltaUpload gg_delta_materials;
		mutable GGDeltaUpload gg_delta_geometries;

		// Geometries for bindless visiblity indexing:
		//	contains in order:
		//		1) meshes * mesh.subsetCount
		//		2) hair particles * 1
		//		3) emitted particles * 1
		//		4) impostors * 1
		wi::graphics::GPUBuffer geometryUploadBuffer[wi::graphics::GraphicsDevice::GetBufferCount()];
		ShaderGeometry* geometryArrayMapped = nullptr;
		size_t geometryArraySize = 0;
		wi::graphics::GPUBuffer geometryBuffer;
		std::atomic<uint32_t> geometryAllocator{ 0 };

		// Materials for bindless visibility indexing:
		wi::graphics::GPUBuffer materialUploadBuffer[wi::graphics::GraphicsDevice::GetBufferCount()];
		ShaderMaterial* materialArrayMapped = nullptr;
		size_t materialArraySize = 0;
		wi::graphics::GPUBuffer materialBuffer;
		wi::graphics::GPUBuffer textureStreamingFeedbackBuffer;
		wi::graphics::GPUBuffer textureStreamingFeedbackBuffer_readback[wi::graphics::GraphicsDevice::GetBufferCount()];
		const uint32_t* textureStreamingFeedbackMapped = nullptr;
		uint32_t gg_feedback_frame = 0;			// GGMAX 3.185
		bool gg_feedback_write = true;			// this frame clears the buffer and writes new requests

		// Meshlets:
		wi::graphics::GPUBuffer meshletBuffer;
		std::atomic<uint32_t> meshletAllocator{ 0 };
		// GGMAX 3.185: an object keeps its meshlet range from frame to frame. The parallel jobs handed the ranges out in whatever order they
		// ran, so every instance differed every frame and the delta upload had nothing to skip.
		struct GGKeptRange { uint32_t offset = 0; uint32_t count = ~0u; };
		wi::vector<GGKeptRange> gg_geometry_ranges;		// by mesh index: the same for the meshes' geometry entries
		std::atomic<uint32_t> gg_geometry_end{ 0 };
		uint32_t gg_geometry_packed = 0;
		wi::vector<GGKeptRange> gg_meshlet_ranges;		// by object index
		std::atomic<uint32_t> gg_meshlet_end{ 0 };		// end of the highest range in gg_meshlet_ranges
		uint32_t gg_meshlet_packed = 0;					// gg_meshlet_end after the last full hand out

		// Skinning GPU data containining all bones, all morph descriptions:
		wi::graphics::GPUBuffer skinningUploadBuffer[wi::graphics::GraphicsDevice::GetBufferCount()];
		void* skinningDataMapped = nullptr;
		size_t skinningDataSize = 0;
		wi::graphics::GPUBuffer skinningBuffer;
		std::atomic<uint32_t> skinningAllocator{ 0 };

		// Occlusion query state:
		struct OcclusionResult
		{
			int occlusionQueries[wi::graphics::GraphicsDevice::GetBufferCount()];
			// occlusion result history bitfield (32 bit->32 frame history)
			uint32_t occlusionHistory = ~0u;
			// GGMAX BR-0046 instrument: was the object culled in the frame this query slot was issued?
			bool gg_culled_at_query[wi::graphics::GraphicsDevice::GetBufferCount()] = {};
			// GGMAX 3.185: an object whose last queries all came back visible is asked again every gg_occlusion_query_interval-th
			// frame; in between it counts as visible (no query = visible, as ever). One hidden result, or a frame outside the
			// view, brings back a query every frame, so hiding takes only the few frames until its turn longer.
			uint8_t gg_seen = 0;	// visible results in a row
			bool gg_query_skipped[wi::graphics::GraphicsDevice::GetBufferCount()] = {};

			bool IsOccluded() const
			{
				// Conservative occlusion test: visible in ANY frame of the window means visible now;
				// only if every frame in the window came back occluded is the object culled. That
				// hysteresis absorbs the query latency (results are BufferCount frames behind) and
				// stops a marginal query flickering an object in and out.
				//
				// ★★★ GGMAX 3.28: the window was the FULL 32 bits, and that made occlusion culling
				// structurally unable to work while the camera turns.
				//
				// A query slot is only allocated inside the frustum-visible branch
				// (wiRenderer.cpp:4599), so an object OUTSIDE the frustum takes the `query_id < 0`
				// fail-open path every frame and refills its history with 1s. Re-entering the frustum
				// it must then collect 32 CONSECUTIVE occluded frames from scratch - 0.7 s at 45 fps.
				// At 180 deg/s a 60 deg FOV sweeps past in 0.33 s, so the requirement cannot be met and
				// nothing is ever culled. Measured on TESTPRO2: parked 55 draws/frame, rotating 649,
				// and rotating-with-occlusion-OFF costs the SAME as rotating-with-it-ON.
				//
				// ⚠ Do NOT 'fix' this by allocating queries for out-of-frustum objects. The fail-open
				// is correct - an object with no fresh result MUST be drawn. The bug is the length of
				// the window, not the direction of the failure.
				return (occlusionHistory & gg_occlusion_history_mask) == 0;
			}
		};
		mutable wi::vector<OcclusionResult> occlusion_results_objects;
		wi::graphics::GPUQueryHeap queryHeap;
		wi::graphics::GPUBuffer queryResultBuffer[arraysize(OcclusionResult::occlusionQueries)];
		wi::graphics::GPUBuffer queryPredicationBuffer;
		uint32_t queryheap_idx = 0;
		mutable std::atomic<uint32_t> queryAllocator{ 0 };

		// Surfel GI resources:
		struct SurfelGI
		{
			mutable bool cleared = false;
			wi::graphics::GPUBuffer surfelBuffer;
			wi::graphics::GPUBuffer dataBuffer;
			wi::graphics::GPUBuffer varianceBuffer;
			wi::graphics::GPUBuffer aliveBuffer[2];
			wi::graphics::GPUBuffer deadBuffer;
			wi::graphics::GPUBuffer statsBuffer;
			wi::graphics::GPUBuffer indirectBuffer;
			wi::graphics::GPUBuffer gridBuffer;
			wi::graphics::GPUBuffer cellBuffer;
			wi::graphics::GPUBuffer rayBuffer;
			wi::graphics::Texture momentsTexture;
		} surfelgi;

		// DDGI resources:
		struct DDGI
		{
			uint frame_index = 0;
			uint3 grid_dimensions = uint3(32, 8, 32); // The scene extents will be subdivided into a grid of this resolution, each grid cell will have one probe
			float3 grid_min = float3(-1, -1, -1);
			float3 grid_max = float3(1, 1, 1);
			float smooth_backface = 0.01f; // smoothness of backface test
			wi::graphics::GPUBuffer ray_buffer;
			wi::graphics::GPUBuffer variance_buffer;
			wi::graphics::GPUBuffer raycount_buffer;
			wi::graphics::GPUBuffer rayallocation_buffer;
			wi::graphics::GPUBuffer probe_buffer;
			wi::graphics::Texture depth_texture;

			void Serialize(wi::Archive& archive);
		} ddgi;

		// Voxel GI resources:
		struct VXGI
		{
			uint32_t res = 64;
			float rayStepSize = 1;
			float maxDistance = 100.0f;
			struct ClipMap
			{
				float voxelsize = 0.125;
				XMFLOAT3 center = XMFLOAT3(0, 0, 0);
				XMINT3 offsetfromPrevFrame = XMINT3(0, 0, 0);
				XMFLOAT3 extents = XMFLOAT3(0, 0, 0);
			} clipmaps[VXGI_CLIPMAP_COUNT];
			uint32_t clipmap_to_update = 0;

			wi::graphics::Texture radiance;
			wi::graphics::Texture prev_radiance;
			wi::graphics::Texture render_atomic;
			wi::graphics::Texture sdf;
			wi::graphics::Texture sdf_temp;
			mutable bool pre_clear = true;
		} vxgi;

		EnvironmentProbeComponent global_dynamic_probe; // when no envprobes are placed, this will be the fallback

		// Impostor state:
		static constexpr uint32_t maxImpostorCount = 8;
		static constexpr uint32_t impostorTextureDim = 128;
		wi::graphics::Texture impostorDepthStencil;
		wi::graphics::Texture impostorRenderTarget_Albedo_MSAA;
		wi::graphics::Texture impostorRenderTarget_Normal_MSAA;
		wi::graphics::Texture impostorRenderTarget_Surface_MSAA;
		wi::graphics::Texture impostorRenderTarget_Albedo;
		wi::graphics::Texture impostorRenderTarget_Normal;
		wi::graphics::Texture impostorRenderTarget_Surface;
		wi::graphics::Texture impostorArray;
		wi::graphics::GPUBuffer impostorBuffer;
		uint32_t allocated_impostor_capacity = 0;
		MeshComponent::BufferView impostor_ib32;
		MeshComponent::BufferView impostor_ib16;
		MeshComponent::BufferView impostor_vb_pos;
		MeshComponent::BufferView impostor_vb_nor;
		MeshComponent::BufferView impostor_data;
		MeshComponent::BufferView impostor_indirect;
		wi::graphics::Format impostor_ib_format = wi::graphics::Format::R32_UINT;
		uint32_t impostorInstanceOffset = ~0u;
		uint32_t impostorGeometryOffset = ~0u;
		uint32_t impostorMaterialOffset = ~0u;

		wi::EmittedParticleSystem rainEmitter;
		MaterialComponent rainMaterial;
		uint32_t rainInstanceOffset = ~0u;
		uint32_t rainGeometryOffset = ~0u;
		uint32_t rainMaterialOffset = ~0u;
		LightComponent rain_blocker_dummy_light;

		std::atomic<uint32_t> lightmap_request_allocator{ 0 };
		wi::vector<uint32_t> lightmap_requests;
		wi::vector<TransformComponent> transforms_temp;

		// CPU/GPU Colliders:
		wi::vector<uint8_t> collider_deinterleaved_data;
		uint32_t collider_count_cpu = 0;
		uint32_t collider_count_gpu = 0;
		wi::primitive::AABB* aabb_colliders_cpu = nullptr;
		wi::primitive::AABB* aabb_colliders_gpu = nullptr;
		ColliderComponent* colliders_cpu = nullptr;
		ColliderComponent* colliders_gpu = nullptr;
		wi::BVH collider_bvh;
		wi::BVH collider_bvh_next;
		wi::jobsystem::context collider_bvh_workload;
		void CountCPUandGPUColliders();

		// Ocean GPU state:
		wi::Ocean ocean;
		void OceanRegenerate() { ocean.Create(weather.oceanParameters); }

		// Simple water ripple sprites:
		mutable wi::vector<wi::Sprite> waterRipples;
		void PutWaterRipple(const XMFLOAT3& pos);
		void PutWaterRipple(const std::string& image, const XMFLOAT3& pos);

		wi::graphics::GPUBuffer voxelgrid_gpu; // primary CPU voxelgrid uploaded to GPU

		// Animation processing optimizer:
		struct AnimationQueue
		{
			// The animations within one queue must be processed on the same thread in order
			wi::vector<AnimationComponent*> animations; // pointers for one frame only!
			wi::unordered_set<wi::ecs::Entity> entities;
		};
		wi::vector<AnimationQueue> animation_queues; // different animation queues can be processed in different threads in any order
		size_t animation_queue_count = 0; // to avoid resizing animation queues downwards because the internals for them needs to be reallocated in that case
		wi::jobsystem::context animation_dependency_scan_workload;
		void ScanAnimationDependencies();

		wi::vector<SpringComponent*> spring_queues; // these indicate which chains can be updated on separate threads
		wi::jobsystem::context spring_dependency_scan_workload;
		void ScanSpringDependencies();
		void UpdateSpringsTopDownRecursive(SpringComponent* parent_spring, SpringComponent& spring);

		float wetmap_fadeout_time = 0;
		bool IsWetmapProcessingRequired() const;

		void StartBuildTopDownHierarchy();
		void WaitBuildTopDownHierarchy() const;
		void RefreshHierarchyTopdownFromParent(wi::ecs::Entity entity);

		// Update all components by a given timestep (in seconds):
		//	This is an expensive function, prefer to call it only once per frame!
		virtual void Update(float dt);
		// Remove everything from the scene that it owns:
		virtual void Clear();
		// Merge an other scene into this.
		//	The contents of the other scene will be lost (and moved to this)!
		//  Any references to entities or components from the other scene will now reference them in this scene.
		virtual void Merge(Scene& other);
		// Similar to merge but skipping some things that are safe to skip within the Update loop
		void MergeFastInternal(Scene& other);
		// Create a copy of prefab and merge it into this.
		//	prefab		: source scene to be copied from
		//	attached	: if true, everything from prefab will be attached to a root entity
		//	returns new root entity if attached is set to true, otherwise returns INVALID_ENTITY
		virtual wi::ecs::Entity Instantiate(Scene& prefab, bool attached = false);
		// Finds all entities in the scene that have any components attached
		void FindAllEntities(wi::unordered_set<wi::ecs::Entity>& entities) const;

		// Removes (deletes) a specific entity from the scene (if it exists):
		//	recursive	: also removes children if true
		//	keep_sorted	: remove all components while keeping sorted order (slow)
		void Entity_Remove(wi::ecs::Entity entity, bool recursive = true, bool keep_sorted = false);
		// Finds the first entity by the name (if it exists, otherwise returns INVALID_ENTITY):
		//	ancestor : you can specify an ancestor entity if you only want to find entities that are descendants of ancestor entity
		wi::ecs::Entity Entity_FindByName(const std::string& name, wi::ecs::Entity ancestor = wi::ecs::INVALID_ENTITY);
		// Duplicates all of an entity's components and creates a new entity with them (recursively keeps hierarchy):
		wi::ecs::Entity Entity_Duplicate(wi::ecs::Entity entity);
		// Check whether entity is a descendant of ancestor
		//	returns true if entity is in the hierarchy tree of ancestor, false otherwise
		bool Entity_IsDescendant(wi::ecs::Entity entity, wi::ecs::Entity ancestor) const;

		enum class EntitySerializeFlags
		{
			NONE = 0,
			RECURSIVE = 1 << 0, // children entities will be also serialized
			KEEP_INTERNAL_ENTITY_REFERENCES = 1 << 1, // entity handles inside components will be kept intact, they won't use remapping of wi::ecs::EntitySerializer
		};
		// Serializes entity and all of its components to archive:
		//	archive		: archive used for serializing data
		//	seri		: serializer state for entity component system
		//	entity		: if archive is in write mode, this is the entity to serialize. If archive is in read mode, it should be INVALID_ENTITY
		//	flags		: specify options as EntitySerializeFlags bits to control internal behaviour
		//
		//	Returns either the new entity that was read, or the original entity that was written
		wi::ecs::Entity Entity_Serialize(
			wi::Archive& archive,
			wi::ecs::EntitySerializer& seri,
			wi::ecs::Entity entity = wi::ecs::INVALID_ENTITY,
			EntitySerializeFlags flags = EntitySerializeFlags::RECURSIVE
		);

		wi::ecs::Entity Entity_CreateTransform(
			const std::string& name
		);
		wi::ecs::Entity Entity_CreateMaterial(
			const std::string& name
		);
		wi::ecs::Entity Entity_CreateObject(
			const std::string& name
		);
		wi::ecs::Entity Entity_CreateMesh(
			const std::string& name
		);
		wi::ecs::Entity Entity_CreateLight(
			const std::string& name,
			const XMFLOAT3& position = XMFLOAT3(0, 0, 0),
			const XMFLOAT3& color = XMFLOAT3(1, 1, 1),
			float intensity = 1,
			float range = 10,
			LightComponent::LightType type = LightComponent::POINT,
			float outerConeAngle = XM_PIDIV4,
			float innerConeAngle = 0
		);
		wi::ecs::Entity Entity_CreateForce(
			const std::string& name,
			const XMFLOAT3& position = XMFLOAT3(0, 0, 0)
		);
		wi::ecs::Entity Entity_CreateEnvironmentProbe(
			const std::string& name,
			const XMFLOAT3& position = XMFLOAT3(0, 0, 0)
		);
		wi::ecs::Entity Entity_CreateDecal(
			const std::string& name,
			const std::string& textureName,
			const std::string& normalMapName = ""
		);
		wi::ecs::Entity Entity_CreateCamera(
			const std::string& name,
			float width, float height, float nearPlane = 0.01f, float farPlane = 1000.0f, float fov = XM_PIDIV4
		);
		wi::ecs::Entity Entity_CreateEmitter(
			const std::string& name,
			const XMFLOAT3& position = XMFLOAT3(0, 0, 0)
		);
		wi::ecs::Entity Entity_CreateHair(
			const std::string& name,
			const XMFLOAT3& position = XMFLOAT3(0, 0, 0)
		);
		wi::ecs::Entity Entity_CreateSound(
			const std::string& name,
			const std::string& filename,
			const XMFLOAT3& position = XMFLOAT3(0, 0, 0)
		);
		wi::ecs::Entity Entity_CreateVideo(
			const std::string& name,
			const std::string& filename
		);
		wi::ecs::Entity Entity_CreateCube(
			const std::string& name
		);
		wi::ecs::Entity Entity_CreatePlane(
			const std::string& name
		);
		wi::ecs::Entity Entity_CreateSphere(
			const std::string& name,
			float radius = 1,
			uint32_t latitudeBands = 64,
			uint32_t longitudeBands = 64
		);
		wi::ecs::Entity Entity_CreateMeshFromData(
			const std::string& name,
			size_t index_count,
			const uint32_t* indices,
			size_t vertex_count,
			const XMFLOAT3* positions
		);

		// Attaches an entity to a parent:
		//	child_already_in_local_space	:	child won't be transformed from world space to local space
		void Component_Attach(wi::ecs::Entity entity, wi::ecs::Entity parent, bool child_already_in_local_space = false);
		// Detaches the entity from its parent (if it is attached):
		void Component_Detach(wi::ecs::Entity entity);
		// Detaches all children from an entity (if there are any):
		void Component_DetachChildren(wi::ecs::Entity parent);
		// Bakes the transform's current world matrix back to hierarchy local space (if it is part of a hierarchy)
		void Component_TransformWorldToHierarchy(wi::ecs::Entity entity);

		// Gathers all direct and indirect children of an entity
		void GatherChildren(wi::ecs::Entity parent, wi::vector<wi::ecs::Entity>& children) const;

		// Read/write whole scene into an archive
		void Serialize(wi::Archive& archive);

		void RunAnimationUpdateSystem(wi::jobsystem::context& ctx);
		void RunTransformUpdateSystem(wi::jobsystem::context& ctx);
		void RunHierarchyUpdateSystem(wi::jobsystem::context& ctx);
		void RunExpressionUpdateSystem(wi::jobsystem::context& ctx);
		void RunProceduralAnimationUpdateSystem(wi::jobsystem::context& ctx);
		void RunArmatureUpdateSystem(wi::jobsystem::context& ctx);
		void RunMeshUpdateSystem(wi::jobsystem::context& ctx);
		void RunMaterialUpdateSystem(wi::jobsystem::context& ctx);
		void RunImpostorUpdateSystem(wi::jobsystem::context& ctx);
		void RunObjectUpdateSystem(wi::jobsystem::context& ctx);
		void RunCameraUpdateSystem(wi::jobsystem::context& ctx);
		void RunDecalUpdateSystem(wi::jobsystem::context& ctx);
		void RunProbeUpdateSystem(wi::jobsystem::context& ctx);
		void RunForceUpdateSystem(wi::jobsystem::context& ctx);
		void RunLightUpdateSystem(wi::jobsystem::context& ctx);
		void RunParticleUpdateSystem(wi::jobsystem::context& ctx);
		void RunWeatherUpdateSystem(wi::jobsystem::context& ctx);
		void RunSoundUpdateSystem(wi::jobsystem::context& ctx);
		void RunVideoUpdateSystem(wi::jobsystem::context& ctx);
		void RunScriptUpdateSystem(wi::jobsystem::context& ctx);
		void RunSpriteUpdateSystem(wi::jobsystem::context& ctx);
		void RunFontUpdateSystem(wi::jobsystem::context& ctx);
		void RunCharacterUpdateSystem(wi::jobsystem::context& ctx);
		void RunSplineUpdateSystem(wi::jobsystem::context& ctx);


		struct RayIntersectionResult
		{
			wi::ecs::Entity entity = wi::ecs::INVALID_ENTITY;
			XMFLOAT3 position = XMFLOAT3(0, 0, 0);
			XMFLOAT3 normal = XMFLOAT3(0, 0, 0);
			XMFLOAT4 uv = XMFLOAT4(0, 0, 0, 0);
			XMFLOAT3 velocity = XMFLOAT3(0, 0, 0);
			float distance = FLT_MAX;
			int subsetIndex = -1;
			int vertexID0 = -1;
			int vertexID1 = -1;
			int vertexID2 = -1;
			XMFLOAT2 bary = XMFLOAT2(0, 0);
			XMFLOAT4X4 orientation = wi::math::IDENTITY_MATRIX;
			HumanoidComponent::HumanoidBone humanoid_bone = HumanoidComponent::HumanoidBone::Count;

			constexpr bool operator==(const RayIntersectionResult& other) const
			{
				return entity == other.entity;
			}
		};
		// Given a ray, finds the closest intersection point against all mesh instances or collliders
		//	ray				:	the incoming ray that will be traced
		//	filterMask		:	filter based on type
		//	layerMask		:	filter based on layer
		//	lod				:	specify min level of detail for meshes
		RayIntersectionResult Intersects(const wi::primitive::Ray& ray, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, uint32_t lod = 0) const;

		// Given a ray, finds the first intersection point against all mesh instances or colliders
		//	returns true immediately if intersection was found, false otherwise
		//	ray				:	the incoming ray that will be traced
		//	filterMask		:	filter based on type
		//	layerMask		:	filter based on layer
		//	lod				:	specify min level of detail for meshes
		bool IntersectsFirst(const wi::primitive::Ray& ray, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, uint32_t lod = 0) const;

		// Given a ray, finds all intersections against all mesh instances or collliders
		void IntersectsAll(wi::vector<RayIntersectionResult>& results, const wi::primitive::Ray& ray, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, uint32_t lod = 0) const;

		struct SphereIntersectionResult
		{
			wi::ecs::Entity entity = wi::ecs::INVALID_ENTITY;
			XMFLOAT3 position = XMFLOAT3(0, 0, 0);
			XMFLOAT3 normal = XMFLOAT3(0, 0, 0);
			XMFLOAT3 velocity = XMFLOAT3(0, 0, 0);
			float depth = 0;
			int subsetIndex = -1;
			XMFLOAT4X4 orientation = wi::math::IDENTITY_MATRIX;
			HumanoidComponent::HumanoidBone humanoid_bone = HumanoidComponent::HumanoidBone::Count;
		};
		// Closest sphere intersection
		SphereIntersectionResult Intersects(const wi::primitive::Sphere& sphere, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, uint32_t lod = 0) const;

		// All sphere intersections
		void IntersectsAll(wi::vector<SphereIntersectionResult>& results, const wi::primitive::Sphere& sphere, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, uint32_t lod = 0) const;

		using CapsuleIntersectionResult = SphereIntersectionResult;
		// Closest capsule intersection
		CapsuleIntersectionResult Intersects(const wi::primitive::Capsule& capsule, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, uint32_t lod = 0) const;

		// All capsule intersections
		void IntersectsAll(wi::vector<CapsuleIntersectionResult>& results, const wi::primitive::Capsule& capsule, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, uint32_t lod = 0) const;

		// Goes through the hierarchy backwards and computes entity's world space matrix:
		XMMATRIX ComputeEntityMatrixRecursive(wi::ecs::Entity entity) const;

		// Goes through the hierarchy backwards and computes parent's world space matrix:
		XMMATRIX ComputeParentMatrixRecursive(wi::ecs::Entity entity) const;

		// Retargets an animation from a Humanoid to an other Humanoid such that the new animation will play back on the destination humanoid
		//	dst			:	destination humanoid that the animation will be fit onto
		//	src			:	the animation to copy, it should already target humanoid bones
		//	bake_data	:	if true, the retargeted data will be baked into a new animation data.
		//					if false, it will reuse the source animation data without creating a new one and retargeting will be applied at runtime on every Update
		//	src_scene	:	(optional) specify if you want to retarget from an other scene. This scene must be kept alive while you use the resulting animation if the data is not baked!
		//					If you use a separate scene, then you mustn't serialize the scene while there are animations referencing the src_scene!
		//
		//	returns entity ID of the new animation or INVALID_ENTITY if retargeting was not successful
		wi::ecs::Entity RetargetAnimation(wi::ecs::Entity dst, wi::ecs::Entity src, bool bake_data, const Scene* src_scene = nullptr);

		// If you don't know which armature the bone is contained in, this function can be used to find the first such armature and return the bone's rest matrix
		//	If not found, and entity has a transform, it returns transform matrix
		//	Otherwise, returns identity matrix
		XMMATRIX GetRestPose(wi::ecs::Entity entity) const;
		XMMATRIX FindBoneRestPose(wi::ecs::Entity bone) { return GetRestPose(bone); }; // back-compat of GetRestPose

		// All triangles of the object will be injected into the voxel grid
		//	subtract: if false (default), voxels will be added, if true then voxels will be removed
		void VoxelizeObject(size_t objectIndex, wi::VoxelGrid& grid, bool subtract = false, uint32_t lod = 0);

		// Voxelize all meshes that match the filters into a voxel grid
		void VoxelizeScene(wi::VoxelGrid& voxelgrid, bool subtract = false, uint32_t filterMask = wi::enums::FILTER_ALL, uint32_t layerMask = ~0, uint32_t lod = 0);

		// Get the current position on the surface of an object, tracked by the triangle barycentrics
		XMFLOAT3 GetPositionOnSurface(wi::ecs::Entity objectEntity, int vertexID0, int vertexID1, int vertexID2, const XMFLOAT2& bary) const;

		// Resets pose of the specified entity to bind pose
		//	this will search for all armatures that are descendants of the entity and set all bone matrices to the their bind matrix
		void ResetPose(wi::ecs::Entity entity);

		// Returns the approximate position on the ocean surface seen from a position in world space.
		//	If current weather doesn't have ocean enabled, returns the world position itself.
		//	The result position is approximate because it involves reading back from GPU to the CPU, so the result can be delayed compared to the current GPU simulation.
		//	Note that the input position to this function will be taken on the XZ plane and modified by the displacement map's XZ value, and the Y (vertical) position will be taken from the ocean water height and displacement map only.
		XMFLOAT3 GetOceanPosAt(const XMFLOAT3& worldPosition) const;

		// Computes the LOD for an object AABB for a given view projection matrix
		uint32_t ComputeObjectLODForView(const ObjectComponent& object, const wi::primitive::AABB& aabb, const MeshComponent& mesh, const XMMATRIX& ViewProjection) const;

		// If somehow NANs happened in TransformComponents, this will clear them up and rename them with _nanfix postfix to help filtering them
		void FixupNans();

		// Duplicate colliders will be removed from the scene
		void DeleteDuplicateColliders();

	private:
		void UpdateHumanoidFacings();

	};

	// ★ GGMAX 3.92: is this armature being HELD this frame by Reduction Scale?
	//
	// THE CANONICAL PREDICATE. 3.25n's whole lesson was that the parts of a character must
	// read ONE decision rather than each compute its own, so a third hand-rolled copy of
	// `gg_anim_armature_update[armatures.GetIndex(id)] == 0` is exactly the drift this family
	// grows from. New readers call this. The two existing readers - the animation skip at
	// wiScene.cpp:2522 and the skinning dispatch at wiRenderer.cpp:6810 - still have their own
	// inline copies and should be migrated to this when someone is next in there; they are
	// left alone here only to keep this fix to the defect.
	// GGMAX 3.107: the skinning dispatch no longer reads the armature vector at all - it reads
	// MeshComponent::gg_skin_held, the per-mesh decision RunMeshUpdateSystem made from this
	// predicate plus the fresh-streamout guard.
	bool gg_anim_armature_held(const Scene& scene, wi::ecs::Entity armatureID);

	// GGMAX 3.92 diagnostic: skinned meshes whose streamout ping-pong was suppressed this
	// frame. 0 while Reduction Scale is off or during the post-load grace. Printed by
	// DUMP_ANIMREDUCTION - it is the number that proves the gate is live.
	extern std::atomic<uint32_t> gg_anim_meshes_held;

	// GGMAX 3.107: fresh-streamout guard - a mesh whose streamout has never been written is never
	// held (wiScene.cpp RunMeshUpdateSystem). gg_skin_fresh_guard is the harness A/B lever
	// (SET_SKINFRESHGUARD); gg_skin_fresh_report prints the event count and the last 8 events.
	extern bool gg_skin_fresh_guard;
	extern std::atomic<uint32_t> gg_skin_fresh_total;
	extern uint32_t gg_skin_drawn_garbage;     // render-side truth: held meshes drawn from an unwritten half
	extern uint32_t gg_skin_drawn_stale;       // ... drawn from a written half that is not the newest pose
	extern uint32_t gg_skin_sameframe_updates; // scene updates that were not the first of their frame
	void gg_skin_fresh_note(wi::ecs::Entity mesh, wi::ecs::Entity armature);
	int gg_skin_fresh_report(char* out, int size);

	// Returns skinned vertex position
	//	N : normal (out, optional)
	XMVECTOR SkinVertex(const MeshComponent& mesh, const wi::vector<ShaderTransform>& boneData, uint32_t index, XMVECTOR* N = nullptr);
	// Returns skinned vertex position in armature local space
	//	N : normal (out, optional)
	XMVECTOR SkinVertex(const MeshComponent& mesh, const ArmatureComponent& armature, uint32_t index, XMVECTOR* N = nullptr);
	// Returns skinned vertex position of soft body in world space
	//	N : normal (out, optional)
	XMVECTOR SkinVertex(const MeshComponent& mesh, const SoftBodyPhysicsComponent& softbody, uint32_t index, XMVECTOR* N = nullptr);


	// Helper that manages a global scene
	//	(You don't need to use it, but it's an option for simplicity)
	inline Scene& GetScene()
	{
		static Scene scene;
		return scene;
	}

	// Helper that manages a global camera
	//	(You don't need to use it, but it's an option for simplicity)
	inline CameraComponent& GetCamera()
	{
		static CameraComponent camera;
		return camera;
	}

	// Helper function to open a wiscene file and add the contents to the global scene
	//	fileName		:	file path
	//	transformMatrix	:	everything will be transformed by this matrix (optional)
	//	attached		:	if true, everything will be attached to a base entity
	//
	//	returns INVALID_ENTITY if attached argument was false, else it returns the base entity handle
	wi::ecs::Entity LoadModel(const std::string& fileName, const XMMATRIX& transformMatrix = XMMatrixIdentity(), bool attached = false);

	// Helper function to open a wiscene file and add the contents to the specified scene. This is thread safe as it doesn't modify global scene
	//	scene			:	the scene that will contain the model
	//	fileName		:	file path
	//	transformMatrix	:	everything will be transformed by this matrix (optional)
	//	attached		:	if true, everything will be attached to a base entity
	//
	//	returns INVALID_ENTITY if attached argument was false, else it returns the base entity handle
	wi::ecs::Entity LoadModel(Scene& scene, const std::string& fileName, const XMMATRIX& transformMatrix = XMMatrixIdentity(), bool attached = false);

	// Helper function to open a wiscene file and add the contents to the global scene
	//	fileName		:	file path
	//	transformMatrix	:	everything will be transformed by this matrix (optional)
	//	rootEntity		:	specify entity to attach whole scene to (optional)
	void LoadModel2(const std::string& fileName, const XMMATRIX& transformMatrix = XMMatrixIdentity(), wi::ecs::Entity rootEntity = wi::ecs::INVALID_ENTITY);

	// Helper function to open a wiscene file and add the contents to the specified scene. This is thread safe as it doesn't modify global scene
	//	scene			:	the scene that will contain the model
	//	fileName		:	file path
	//	transformMatrix	:	everything will be transformed by this matrix (optional)
	//	rootEntity		:	specify entity to attach whole scene to (optional)
	void LoadModel2(Scene& scene, const std::string& fileName, const XMMATRIX& transformMatrix = XMMatrixIdentity(), wi::ecs::Entity rootEntity = wi::ecs::INVALID_ENTITY);

	// Deprecated, use Scene::Intersects() function instead
	using PickResult = Scene::RayIntersectionResult;
	PickResult Pick(const wi::primitive::Ray& ray, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, const Scene& scene = GetScene(), uint32_t lod = 0);

	// Deprecated, use Scene::Intersects() function instead
	using SceneIntersectSphereResult = Scene::SphereIntersectionResult;
	SceneIntersectSphereResult SceneIntersectSphere(const wi::primitive::Sphere& sphere, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, const Scene& scene = GetScene(), uint32_t lod = 0);

	// Deprecated, use Scene::Intersects() function instead
	using SceneIntersectCapsuleResult = Scene::SphereIntersectionResult;
	SceneIntersectCapsuleResult SceneIntersectCapsule(const wi::primitive::Capsule& capsule, uint32_t filterMask = wi::enums::FILTER_OPAQUE, uint32_t layerMask = ~0, const Scene& scene = GetScene(), uint32_t lod = 0);

}

template<>
struct enable_bitmask_operators<wi::scene::Scene::EntitySerializeFlags> {
	static constexpr bool enable = true;
};
