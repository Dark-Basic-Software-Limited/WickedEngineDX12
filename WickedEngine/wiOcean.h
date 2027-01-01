#pragma once
#include "CommonInclude.h"
#include "wiGraphicsDevice.h"
#include "wiFFTGenerator.h"
#include "wiScene_Decl.h"
#include "wiMath.h"

namespace wi
{
	extern uint32_t gg_ocean_grid_detail; // GGMAX 3.185, see wiOcean.cpp
	extern float gg_ocean_sim_rate;

	class Ocean
	{
	public:
		struct OceanParameters
		{
			// Must be power of 2.
			int dmap_dim = 512;
			// Typical value is 1000 ~ 2000
			float patch_length = 50.0f;

			// Adjust the time interval for simulation.
			float time_scale = 0.3f;
			// Amplitude for transverse wave. Around 1.0
			float wave_amplitude = 1000.0f;
			// Wind direction. Normalization not required.
			XMFLOAT2 wind_dir = XMFLOAT2(0.8f, 0.6f);
			// Around 100 ~ 1000
			float wind_speed = 600.0f;
			// This value damps out the waves against the wind direction.
			// Smaller value means higher wind dependency.
			float wind_dependency = 0.07f;
			// The amplitude for longitudinal wave. Must be positive.
			float choppy_scale = 1.3f;


			XMFLOAT4 waterColor = XMFLOAT4(0.0f, 2.0f / 255.0f, 6.0f / 255.0f, 0.6f);
			XMFLOAT4 extinctionColor = XMFLOAT4(0, 0.9f, 1, 1);
			float waterHeight = 0.0f;
			uint32_t surfaceDetail = 4;
			float surfaceDisplacementTolerance = 2;
			// Converts world units to the meters the shore/wave foam math was tuned in.
			// 1 = stock (world is in meters). GGMAX worlds are inch-scaled and pass ~0.0254.
			float foam_unit_scale = 1.0f;
			// Artistic multiplier on final foam intensity (1 = stock look).
			float foam_amount = 1.0f;
			// Scales ONLY the refraction normal lookup used for the underwater light ripples
			// ("caustics") cast on the seabed, decoupling their size from patch_length - which
			// otherwise also drives wave size, so you cannot enlarge one without the other.
			// 1 = stock (ripple size welded to patch_length); <1 = larger ripples.
			float caustic_scale = 1.0f;

			// GG delta 1.23: underwater screen effect (underwaterCS) decoupled from the water
			// SURFACE colour/alpha, so a designer can keep transparent surface water while still
			// controlling how the SUBMERGED view fogs. underwater_fog_density 0 = fall back to
			// waterColor.a (stock behaviour); >0 = independent fog. underwater_color = the colour
			// the submerged view fogs toward (rgb; a unused). Both driven by GG's "Underwater
			// Color" + "Underwater Fog" Water-panel controls.
			float underwater_fog_density = 0.0f;
			XMFLOAT4 underwater_color = XMFLOAT4(0.0f, 0.05f, 0.12f, 1.0f);

			// GG delta 1.24: tints the see-through (refraction) SURFACE view toward waterColor.rgb
			// with depth, so a chosen "Water Base Color" is visible even on fully-transparent water
			// (waterColor.a == 0) — clear shallows, coloured depths, like real water absorbing light.
			// 0 = off (stock: base colour only shows through opacity/alpha). Larger = colour reached
			// over less depth.
			float water_color_depth = 0.0f;

			// GG BR-0039: DX11's water fog on the see-through. The refraction fades toward the LIT
			// water colour (the surface's own albedo * diffuse) with the view-ray thickness of water
			// t: fade = exp(-4 (t - min) / (max - min)), capped at 1 - min_amount - DX11's
			// oceanSurfacePS water fog. Camera above water only (below, underwaterCS fogs the view).
			// water_fog_max 0 = off (stock). World units (GG: inches).
			float water_fog_min = 0.0f;
			float water_fog_max = 0.0f;
			float water_fog_min_amount = 0.0f;
		};
		void Create(const OceanParameters& params);

		void UpdateDisplacementMap(wi::graphics::CommandList cmd) const;
		void RenderForOcclusionTest(const wi::scene::CameraComponent& camera, wi::graphics::CommandList cmd) const;
		void Render(const wi::scene::CameraComponent& camera, wi::graphics::CommandList cmd) const;

		void CopyDisplacementMapReadback(wi::graphics::CommandList cmd) const;

		const wi::graphics::Texture* getDisplacementMap() const;
		const wi::graphics::Texture* getGradientMap() const;

		static void Initialize();

		bool IsValid() const { return displacementMap.IsValid(); }

		// GGMAX 3.159 (BR-0009): a HARD upper bound on |vertical displacement| for these params, set by Create:
		// height = Re(sum_k ht(k) e^ikx) with |ht(k)| <= |h0(k)| + |h0(-k)|, so |height| <= 2 * sum |h0|. The terrain wetmap
		// cull (wiRenderer RefreshWetmaps) widens its wave bound to it. 0 until the ocean is created.
		float gg_height_bound = 0.0f;

		// occlusion result history bitfield (32 bit->32 frame history)
		mutable uint32_t occlusionHistory = ~0u;
		mutable double gg_last_sim_ms = -1; // GGMAX 3.185: when the waves were last worked out, -1 = never
		mutable int occlusionQueries[wi::graphics::GraphicsDevice::GetBufferCount()];
		inline bool IsOccluded() const
		{
			// Perform a conservative occlusion test:
			// If it is visible in any frames in the history, it is determined visible in this frame
			// But if all queries failed in the history, it is occluded.
			// If it pops up for a frame after occluded, it is visible again for some frames
			return occlusionHistory == 0;
		}

		// Return the position at world space modified by the ocean displacement map
		XMFLOAT3 GetDisplacedPosition(const XMFLOAT3& worldPosition) const;

		OceanParameters params;

	protected:
		wi::graphics::Texture displacementMap;		// (RGBA32F)
		wi::graphics::Texture gradientMap;			// (RGBA16F)

		wi::graphics::Texture displacementMap_readback[wi::graphics::GraphicsDevice::GetBufferCount()];		// (RGBA32F)
		mutable bool displacement_readback_valid[arraysize(displacementMap_readback)] = {};
		mutable uint32_t displacement_readback_index = 0;
		mutable int gg_readback_wanted = 0; // GGMAX 3.184: frames the readback still runs, see GetDisplacedPosition

		void initHeightMap(XMFLOAT2* out_h0, float* out_omega);


		// Initial height field H(0) generated by Phillips spectrum & Gauss distribution.
		wi::graphics::GPUBuffer buffer_Float2_H0;

		// Angular frequency
		wi::graphics::GPUBuffer buffer_Float_Omega;

		// Height field H(t), choppy field Dx(t) and Dy(t) in frequency domain, updated each frame.
		wi::graphics::GPUBuffer buffer_Float2_Ht;

		// Height & choppy buffer in the space domain, corresponding to H(t), Dx(t) and Dy(t)
		wi::graphics::GPUBuffer buffer_Float_Dxyz;


		wi::graphics::GPUBuffer constantBuffer;
		mutable wi::graphics::GPUBuffer indexBuffer;
		mutable wi::graphics::GPUBuffer indexBuffer_occlusionTest;
	};
}
