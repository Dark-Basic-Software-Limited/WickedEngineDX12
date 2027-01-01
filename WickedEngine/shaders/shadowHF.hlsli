#ifndef WI_SHADOW_HF
#define WI_SHADOW_HF
#include "globals.hlsli"

#define SHADOW_SAMPLING_DISK			// enables disk pattern sampling of shadows, otherwise it uses a fixed grid kernel
//#define SHADOW_SAMPLING_DITHERING		// enables dithering and temporal dithering for sampling, with this, shadows can use lower sample count but noise might be visible
//#define SHADOW_SAMPLING_PCSS			// enables penumbra computation based on blocker search (percentage closer soft shadows)

#ifdef SHADOW_SAMPLING_DISK

// "Vogel disk" sampling pattern based on: https://github.com/corporateshark/poisson-disk-generator/blob/master/PoissonGenerator.h
//	Baked values are remapped from [0, 1] range into [-1, 1] range by doing: value * 2 - 1
//	To change sampling count, simply uncomment the block that you want and comment the other blocks
static const half2 vogel_points[] = {

	//// 4 sample version:
	//half2(0.353553, 0.000000),
	//half2(-0.451560, 0.413635),
	//half2(0.069174, -0.787537),
	//half2(0.569060, 0.742409),

	//// 8 sample version:
	//float2(0.25000000, 0.00000000),
	//float2(-0.31930089, 0.29248416),
	//float2(0.04891348, -0.55687296),
	//float2(0.40238643, 0.52496207),
	//float2(-0.73851585, -0.13074535),
	//float2(0.69968677, -0.44490278),
	//float2(-0.23419666, 0.87043202),
	//float2(-0.44604915, -0.85938364),

	// 16 sample version:
	float2(0.17677665, 0.00000000),
	float2(-0.22577983, 0.20681751),
	float2(0.03458714, -0.39376867),
	float2(0.28453016, 0.37120426),
	float2(-0.52220953, -0.09245092),
	float2(0.49475324, -0.31459379),
	float2(-0.16560209, 0.61548841),
	float2(-0.31540442, -0.60767603),
	float2(0.68456841, 0.25023210),
	float2(-0.71235347, 0.29377294),
	float2(0.34362423, -0.73360229),
	float2(0.25340176, 0.80903494),
	float2(-0.76454973, -0.44352412),
	float2(0.89722824, -0.19680285),
	float2(-0.54790950, 0.77848911),
	float2(-0.12594837, -0.97615927),

	//// 32 sample version:
	//float2(0.12500000, 0.00000000),
	//float2(-0.15965044, 0.14624202),
	//float2(0.02445674, -0.27843648),
	//float2(0.20119321, 0.26248097),
	//float2(-0.36925793, -0.06537271),
	//float2(0.34984338, -0.22245139),
	//float2(-0.11709833, 0.43521595),
	//float2(-0.22302461, -0.42969179),
	//float2(0.48406291, 0.17694080),
	//float2(-0.50370997, 0.20772886),
	//float2(0.24297905, -0.51873517),
	//float2(0.17918217, 0.57207417),
	//float2(-0.54061830, -0.31361890),
	//float2(0.63443625, -0.13916063),
	//float2(-0.38743055, 0.55047488),
	//float2(-0.08905894, -0.69024885),
	//float2(0.54879880, 0.46308208),
	//float2(-0.73889750, 0.03009081),
	//float2(0.53931046, -0.53597510),
	//float2(-0.03660476, 0.77976608),
	//float2(-0.51236552, -0.61490381),
	//float2(0.81227481, 0.10993028),
	//float2(-0.68869931, 0.47834957),
	//float2(0.18879366, -0.83590192),
	//float2(0.43436146, 0.75957572),
	//float2(-0.85019755, -0.27210116),
	//float2(0.82646751, -0.38088906),
	//float2(-0.35873961, 0.85479879),
	//float2(-0.31848884, -0.88836360),
	//float2(0.84942913, 0.44759941),
	//float2(-0.94430852, 0.24780297),
	//float2(0.53754807, -0.83391672),

	//// 64 sample version:
	//float2(0.08838832, 0.00000000),
	//float2(-0.11288989, 0.10340881),
	//float2(0.01729357, -0.19688433),
	//float2(0.14226508, 0.18560219),
	//float2(-0.26110476, -0.04622549),
	//float2(0.24737668, -0.15729690),
	//float2(-0.08280104, 0.30774426),
	//float2(-0.15770221, -0.30383801),
	//float2(0.34228420, 0.12511611),
	//float2(-0.35617673, 0.14688647),
	//float2(0.17181218, -0.36680114),
	//float2(0.12670088, 0.40451741),
	//float2(-0.38227487, -0.22176206),
	//float2(0.44861412, -0.09840143),
	//float2(-0.27395475, 0.38924456),
	//float2(-0.06297421, -0.48807967),
	//float2(0.38805938, 0.32744849),
	//float2(-0.52247941, 0.02127743),
	//float2(0.38135004, -0.37899160),
	//float2(-0.02588350, 0.55137777),
	//float2(-0.36229712, -0.43480265),
	//float2(0.57436502, 0.07773244),
	//float2(-0.48698390, 0.33824420),
	//float2(0.13349736, -0.59107190),
	//float2(0.30713987, 0.53710103),
	//float2(-0.60118049, -0.19240457),
	//float2(0.58440077, -0.26932925),
	//float2(-0.25366724, 0.60443401),
	//float2(-0.22520560, -0.62816793),
	//float2(0.60063708, 0.31650054),
	//float2(-0.66772699, 0.17522311),
	//float2(0.38010383, -0.58966815),
	//float2(0.11987054, 0.70245540),
	//float2(-0.57146782, -0.44369137),
	//float2(0.73177743, -0.05970073),
	//float2(-0.50646347, 0.54606068),
	//float2(0.00468481, -0.75517583),
	//float2(0.51353145, 0.56764686),
	//float2(-0.77219379, -0.07265866),
	//float2(0.62647057, -0.47404855),
	//float2(-0.14353156, 0.78243923),
	//float2(-0.42785490, -0.68218595),
	//float2(0.78558588, 0.21660399),
	//float2(-0.73408145, 0.37524915),
	//float2(0.29113102, -0.78138036),
	//float2(0.31661296, 0.78146899),
	//float2(-0.76964480, -0.36634594),
	//float2(0.82370150, -0.25239521),
	//float2(-0.44148487, 0.75026906),
	//float2(-0.18308842, -0.86018378),
	//float2(0.72322643, 0.51575768),
	//float2(-0.89036399, 0.10926771),
	//float2(0.58837402, -0.68856990),
	//float2(0.03153503, 0.91375208),
	//float2(-0.64641660, -0.65856522),
	//float2(0.92991614, 0.04943299),
	//float2(-0.72555935, 0.59697247),
	//float2(0.13294542, -0.93848974),
	//float2(0.54051471, 0.78861046),
	//float2(-0.93917644, -0.21825480),
	//float2(0.84699202, -0.47740650),
	//float2(-0.30459112, 0.93175197),
	//float2(-0.40804350, -0.90003496),
	//float2(0.91606736, 0.39116228),
};

static const min16uint soft_shadow_sample_count = arraysize(vogel_points);
static const half soft_shadow_sample_count_rcp = rcp(soft_shadow_sample_count);

inline half3 sample_shadow(float2 uv, float cmp, float4 uv_clamping, half2 radius, min16uint2 pixel)
{
	Texture2D<half4> texture_shadowatlas = bindless_textures_half4[descriptor_index(GetFrame().texture_shadowatlas_index)];
	Texture2D<half4> texture_shadowatlas_transparent = bindless_textures_half4[descriptor_index(GetFrame().texture_shadowatlas_transparent_index)];
	
	half3 shadow = 0;
	
	// ★★★ GGMAX 3.31a: Super Quick - one tap instead of sixteen.
	//
	// The soft path below samples a 16-point Vogel disk PER LIGHT PER PIXEL. With a dozen point
	// lights that is around 192 shadow samples on every pixel they reach - the largest single
	// per-pixel cost in the object shader, and it scales with light count, which is exactly the
	// superlinear behaviour the owner reported when enabling 12 point lights.
	//
	// ⚠ A one-tap path already exists but only as a COMPILE-TIME build (DISABLE_SOFT_SHADOWMAP)
	// that we do not ship. Branching at runtime on a FRAME-WIDE flag costs nothing measurable:
	// every pixel of every draw takes the same side, so the wave never diverges - the usual
	// objection to branching in a pixel shader does not apply.
	//
	// The trade is hard shadow edges instead of soft. Everything is still shadowed.
	if (GetFrame().options & OPTION_BIT_GG_FAST_SHADOWS)
	{
		const float2 gg_uv = clamp(uv, uv_clamping.xy, uv_clamping.zw);
		half3 gg_pcf = texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, gg_uv, cmp).rrr;
#ifndef DISABLE_TRANSPARENT_SHADOWMAP
		// mirror the soft path exactly, so a coloured transparent shadow does not vanish the
		// moment a user ticks a performance box
		[branch]
		if (GetFrame().options & OPTION_BIT_TRANSPARENTSHADOWS_ENABLED)
		{
		half4 gg_ts = texture_shadowatlas_transparent.SampleLevel(sampler_linear_clamp, gg_uv, 0);
#ifdef TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
		if (gg_ts.a > cmp)
#endif // TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
		{
			gg_pcf *= gg_ts.rgb;
		}
		}
#endif // DISABLE_TRANSPARENT_SHADOWMAP
		return gg_pcf;
	}
	
#ifndef DISABLE_SOFT_SHADOWMAP
	float2 spread = GetFrame().shadow_atlas_resolution_rcp.xy * mad(radius, 8, 2); // remap radius to try to match ray traced shadow result

#ifdef SHADOW_SAMPLING_PCSS
	half z_receiver = cmp;
	half blocker_count = 0;
	half blocker_sum = 0;
	const float search = 2;
	for (float x = -search; x <= search; ++x)
	for (float y = -search; y <= search; ++y)
	{
		const float2 sample_uv = clamp(mad(spread, float2(x, y) * 4, uv), uv_clamping.xy, uv_clamping.zw);
		const half4 depths = texture_shadowatlas.GatherRed(sampler_linear_clamp, sample_uv);
		for (uint d = 0; d < 4; ++d)
		{
			const half depth = depths[d];
			if (depth > z_receiver)
			{
				blocker_count++;
				blocker_sum += depth;
			}
		}
	}
	if (blocker_count > 0)
	{
		half blocker_average = blocker_sum / blocker_count;
		half penumbra = abs(z_receiver - blocker_average);
		penumbra *= 200;
		spread = clamp(spread * penumbra, GetFrame().shadow_atlas_resolution_rcp.xy * 2, spread * 4);
	}
#endif // SHADOW_SAMPLING_PCSS
	
#ifdef SHADOW_SAMPLING_DITHERING
	const half2x2 rot = dither_rot2x2(pixel + GetTemporalAASampleRotation()); // per pixel rotation for every sample
#endif // SHADOW_SAMPLING_DITHERING
	[loop] // decent perf win with loop on the "island" level on AMD
	for (min16uint i = 0; i < soft_shadow_sample_count; ++i)
	{
#ifdef SHADOW_SAMPLING_DITHERING
		float2 sample_uv = mad(mul(vogel_points[i], rot), spread, uv);
#else
		float2 sample_uv = mad(vogel_points[i], spread, uv);
#endif // SHADOW_SAMPLING_DITHERING
#else
		float2 sample_uv = uv;
#endif // DISABLE_SOFT_SHADOWMAP

		sample_uv = clamp(sample_uv, uv_clamping.xy, uv_clamping.zw);
		half3 pcf = texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, sample_uv, cmp).rrr;
		
#ifndef DISABLE_TRANSPARENT_SHADOWMAP
		// ★ GGMAX 3.33: runtime gate. With transparent shadows off (the default) this samples a
		// 1x1 white texture and multiplies by 1 - identical output, 16 fetches per light per pixel.
		[branch]
		if (GetFrame().options & OPTION_BIT_TRANSPARENTSHADOWS_ENABLED)
		{
		half4 transparent_shadow = texture_shadowatlas_transparent.SampleLevel(sampler_linear_clamp, sample_uv, 0);
#ifdef TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
		if (transparent_shadow.a > cmp)
#endif // TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
		{
			pcf *= transparent_shadow.rgb;
		}
		}
#endif // DISABLE_TRANSPARENT_SHADOWMAP

		shadow += pcf;
		
#ifndef DISABLE_SOFT_SHADOWMAP
	}
	shadow *= soft_shadow_sample_count_rcp;
#endif // DISABLE_SOFT_SHADOWMAP

	return shadow;
}

// This is used to clamp the uvs to last texel center to avoid sampling on the border and overfiltering into a different shadow
inline float4 shadow_border_clamp(in ShaderEntity light, in float slice)
{
	const float2 border_size = 0.75 * GetFrame().shadow_atlas_resolution_rcp;
	const float2 topleft = mad(float2(slice, 0), light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw) + border_size;
	const float2 bottomright = mad(float2(slice + 1, 1), light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw) - border_size;
	return float4(topleft, bottomright);
}

inline half3 shadow_2D(in ShaderEntity light, in float z, in float2 shadow_uv, in uint cascade, min16uint2 pixel = 0)
{
	shadow_uv.x += cascade;
	shadow_uv = mad(shadow_uv, light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw);
	return sample_shadow(shadow_uv, z, shadow_border_clamp(light, cascade), light.GetType() == ENTITY_TYPE_RECTLIGHT ? (half2(light.GetRadius(), light.GetLength()) * 0.025) : light.GetRadius(), pixel);
}

// GGMAX 1.58: DX11-era feathered gather PCF for DIRECTIONAL cascades — verbatim port of the
// DX11 fork's shadowCmpLookup/shadowCascade (WickedRepo lightingHF.hlsli:48-184). What it does
// differently from sample_shadow above:
//   - depths fetched RAW via point-clamp Gather (through the float bindless view — the half4
//     view would quantize D32 below the feather width) and compared in ALU,
//   - occlusion gets a graded depth FEATHER: saturate((stored - receiver) * 65536/(cascade+1))
//     so marginal occluders shade partially instead of binary-popping (the DX11 anti-flicker
//     tolerance the hard SampleCmp path lost),
//   - manual bilinear of the 4 gathered results,
//   - distance-based tap count: 8 taps near the camera stepping down to 1 beyond ~2334 units.
// Directional-only; spot/point keep the stock path. Designed against D32 float shadow depth.
static const float2 gg_feather_taps[8] =
{
	float2( 0.0f,  0.0f),
	float2(-1.0f, -1.0f),
	float2( 1.0f,  1.0f),
	float2( 1.0f, -1.0f),
	float2(-1.0f,  1.0f),
	float2( 1.0f,  0.0f),
	float2(-1.0f,  0.0f),
	float2( 0.0f, -1.0f),
};

// GGMAX 2026-12-09: the body of shadow_2D_feathered, taking the ATLAS uv and its clamp rect directly so the wide-spot RIM maps
// (whose tiles are not equal slices) share the exact same compare. shadow_2D_feathered is unchanged in behaviour.
// GGMAX BR-0063 round 6: max_scale can only WIDEN the feather (sun only - gg_sun_feather_scale); the default never applies.
inline half3 gg_shadow_feathered_atlas(in float z, in float2 shadow_uv, in float4 uv_clamping, in uint cascade, in float camera_distance, in float max_scale = 65536.0)
{
	Texture2D texture_shadowatlas_f = bindless_textures[descriptor_index(GetFrame().texture_shadowatlas_index)];

	// Manual bilinear weights on the atlas-physical texel grid. Computed ONCE from the center
	// tap and shared: the tap offsets below are exact whole texels so the fraction is identical.
	float4 interp;
	interp.xy = frac(shadow_uv * (float2)GetFrame().shadow_atlas_resolution - 0.5);
	interp.zw = 1 - interp.xy;
	interp = interp.zxzx * interp.wwyy;

	// BR-0063 round 6: a widened feather (max_scale below 65536) never exceeds the receiver's own distance to the slot's near edge
	// (1 - z), where casters outside the slot are clamped - so they still shade it fully. The default is not affected.
	const float scaleFactor = min(65536.0 / (cascade + 1u), max(max_scale, rcp(max(1 - z, 1.0 / 65536.0)))); // feather widens per cascade (DX11 constant, D32-scale)
	// GGMAX 2.07f: the distance-stepped tap count is the DX11 DIRECTIONAL formula. DX11's
	// SPOT path (shadowCascadeSpot) used a FIXED 9-tap kernel — no stepping. Applying the
	// stepping to spots (2.07e) created visible brightness DIVIDES along iso-camera-distance
	// contours wherever partial occlusion exists (dappled shadow): each tap-count band
	// averages a different neighborhood. The bands follow the CAMERA (fixed distances from
	// the eye), so they read as screen-attached tile-like divides, and they are shadow-map-
	// resolution independent — the user-reported warehouse artifact. camera_distance < 0 =
	// spot/rect caller = constant 8 taps (DX11 spot parity).
	const int samplenum = camera_distance < 0 ? 8 : (8 - (int)min(camera_distance * 0.003f, 7.0f)); // sun: 8 near .. 1 far (DX11 formula)

	float occlusion = 0;

	// GGMAX 3.185: 5 to 8 of the taps below read 20 to 32 texels that are only 16 different ones (a 4 x 4 block). Read the block with 4 gathers
	// and work out the same sum: all nine taps of a 3 x 3 kernel weigh the block with (1-fx, 1, 1, fx) x (1-fy, 1, 1, fy), less the taps
	// gg_feather_taps does not have. Not where a tap would be clamped to the edge of the map, those pixels keep the loop.
	const float2 gg_texel = GetFrame().shadow_atlas_resolution_rcp.xy;
	[branch]
	if (samplenum >= 5 && all(shadow_uv - gg_texel >= uv_clamping.xy) && all(shadow_uv + gg_texel <= uv_clamping.zw))
	{
		// gather order: x = (0,1), y = (1,1), z = (1,0), w = (0,0); first letter = left / right, second = top / bottom pair of the block
		const float4 dLT = texture_shadowatlas_f.GatherRed(sampler_point_clamp, mad(float2(-1, -1), gg_texel, shadow_uv));
		const float4 dRT = texture_shadowatlas_f.GatherRed(sampler_point_clamp, mad(float2( 1, -1), gg_texel, shadow_uv));
		const float4 dLB = texture_shadowatlas_f.GatherRed(sampler_point_clamp, mad(float2(-1,  1), gg_texel, shadow_uv));
		const float4 dRB = texture_shadowatlas_f.GatherRed(sampler_point_clamp, mad(float2( 1,  1), gg_texel, shadow_uv));
		const float4 oLT = saturate((dLT - z) * scaleFactor);
		const float4 oRT = saturate((dRT - z) * scaleFactor);
		const float4 oLB = saturate((dLB - z) * scaleFactor);
		const float4 oRB = saturate((dRB - z) * scaleFactor);
		// the block by rows, columns -1, 0, 1, 2
		const float4 r0 = float4(oLT.w, oLT.z, oRT.w, oRT.z);
		const float4 r1 = float4(oLT.x, oLT.y, oRT.x, oRT.y);
		const float4 r2 = float4(oLB.w, oLB.z, oRB.w, oRB.z);
		const float4 r3 = float4(oLB.x, oLB.y, oRB.x, oRB.y);
		const float fx = interp.y + interp.w; // the right hand texels' share
		const float fy = interp.z + interp.w; // the bottom texels' share
		const float4 wx = float4(1 - fx, 1, 1, fx);
		occlusion = dot(r0, wx) * (1 - fy) + dot(r1, wx) + dot(r2, wx) + dot(r3, wx) * fy;
		occlusion -= dot(float4(r2.yz, r3.yz), interp);			// ( 0,  1)
		if (samplenum < 8)
			occlusion -= dot(float4(r0.yz, r1.yz), interp);		// ( 0, -1)
		if (samplenum < 7)
			occlusion -= dot(float4(r1.xy, r2.xy), interp);		// (-1,  0)
		if (samplenum < 6)
			occlusion -= dot(float4(r1.zw, r2.zw), interp);		// ( 1,  0)
		occlusion = max(0, occlusion);
	}
	else
	[loop]
	for (int i = 0; i < samplenum; ++i)
	{
		float2 tap_uv = mad(gg_feather_taps[i], GetFrame().shadow_atlas_resolution_rcp.xy, shadow_uv);
		tap_uv = clamp(tap_uv, uv_clamping.xy, uv_clamping.zw);
		float4 depthSamples = texture_shadowatlas_f.GatherRed(sampler_point_clamp, tap_uv);
		float4 occl = depthSamples > z; // reversed-Z: stored nearer the light than receiver = occluded
		occl *= saturate((depthSamples - z) * scaleFactor);
		occlusion += dot(occl.wzxy, interp);
	}
	half3 shadow = (half3)(1 - occlusion / samplenum);

#ifndef DISABLE_TRANSPARENT_SHADOWMAP
	Texture2D<half4> texture_shadowatlas_transparent = bindless_textures_half4[descriptor_index(GetFrame().texture_shadowatlas_transparent_index)];
	half4 transparent_shadow = texture_shadowatlas_transparent.SampleLevel(sampler_linear_clamp, clamp(shadow_uv, uv_clamping.xy, uv_clamping.zw), 0);
#ifdef TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
	if (transparent_shadow.a > z)
#endif // TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
	{
		shadow *= transparent_shadow.rgb;
	}
#endif // DISABLE_TRANSPARENT_SHADOWMAP

	return shadow;
}

inline half3 shadow_2D_feathered(in ShaderEntity light, in float z, in float2 shadow_uv, in uint cascade, in float camera_distance, in float max_scale = 65536.0)
{
	shadow_uv.x += cascade;
	shadow_uv = mad(shadow_uv, light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw);
	return gg_shadow_feathered_atlas(z, shadow_uv, shadow_border_clamp(light, cascade), cascade, camera_distance, max_scale);
}

// GGMAX BR-0063 round 6: "Sun Shadow Softness". The feather above is a fixed fraction (1/65536) of the cascade's depth range.
// The DX11 fork's range was ~1.3 x the camera far distance (or GG's fWickedMaxCenterTest) for every cascade; this engine fits it to the cascade (8 x its
// radius), so the same constant hides far less self-shadow acne in world units. GG sends the feather it wants in WORLD units
// (0 = Default = the constant above); an ortho matrix's depth row has length 1 / range, which turns it into a depth scale.
// ONE width for every slot, not x (cascade + 1) as DX11: up to 3 character slots come before the sun cascades here, so the slot
// index says nothing about distance and the softness would jump as characters come into view. Never narrower than the
// default, and at most 1/16 of the slot's depth range (a character's slot is only a few hundred units deep).
inline float gg_sun_feather_scale(in float4x4 cascade_projection)
{
	const float feather = f16tof32(GetFrame().giboost_packed >> 16u);
	return feather > 0 ? max(rcp(feather * length(cascade_projection[2].xyz)), 16.0) : 65536.0;
}

// GGMAX 2026-12-09 wide-spot RIM shadows (ENTITY_FLAG_LIGHT_SPOT_RIMSHADOW; C++ wiRenderer.cpp gg_spot_rim_shadow_deg and
// CreateSpotRimShadowCams). The spot's strip holds 5 light-aligned maps: [centre 2/6][+X 1/6][-X 1/6][+U 1/6][-U 1/6] of its
// width; their matrices are in slots +1..+5 (slot +0 stays the full-cone matrix). Pick: project through the CENTRE map (its view
// x/y are the light's X/U, ndc = tan / GG_SPOT_RIM_EXPAND); inside |tan| <= 1 it is the centre map, otherwise the rim map of the
// dominant light-space axis. Each map was drawn GG_SPOT_RIM_EXPAND wider than the region picked from it, so the gather near a
// seam reads real depth; the clamp rect keeps every tap inside the chosen tile. Returns false = not covered (lit, like the
// single map's is_saturated gate).
inline bool gg_spot_rim_shadow_coords(in ShaderEntity light, in float3 P, out float2 atlas_uv, out float4 uv_clamping, out float z)
{
	const uint mi = light.GetMatrixIndex();
	float4 c = mul(load_entitymatrix(mi + 1), float4(P, 1));
	const float2 ndc = c.xy / c.w;
	uint tile = 0;
	[branch]
	if (max(abs(ndc.x), abs(ndc.y)) * GG_SPOT_RIM_EXPAND > 1)
	{
		tile = abs(ndc.x) >= abs(ndc.y) ? (ndc.x > 0 ? 1u : 2u) : (ndc.y > 0 ? 3u : 4u);
		c = mul(load_entitymatrix(mi + 1 + tile), float4(P, 1));
	}
	c.xyz /= c.w;
	z = c.z;
	const float2 uv = clipspace_to_uv(c.xy);
	const float x0 = tile == 0 ? 0.0 : (tile + 1) / 6.0;
	const float w = tile == 0 ? 2.0 / 6.0 : 1.0 / 6.0;
	atlas_uv = mad(float2(mad(uv.x, w, x0), uv.y), light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw);
	const float2 border_size = 0.75 * GetFrame().shadow_atlas_resolution_rcp;
	uv_clamping.xy = mad(float2(x0, 0), light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw) + border_size;
	uv_clamping.zw = mad(float2(x0 + w, 1), light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw) - border_size;
	return c.w > 0 && is_saturated(uv);
}
// Engine receivers (lightingHF.hlsli light_spot): the spot's feathered compare (cascade 0 = feather 65536, fixed 8 taps).
inline half3 shadow_spot_rim_feathered(in ShaderEntity light, in float3 P)
{
	float2 atlas_uv;
	float4 uv_clamping;
	float z;
	[branch]
	if (!gg_spot_rim_shadow_coords(light, P, atlas_uv, uv_clamping, z))
		return 1;
	return gg_shadow_feathered_atlas(z, atlas_uv, uv_clamping, 0, -1.0);
}
// GG terrain / trees / grass / water bake (GGTerrain PBR SpotLight): its stock compare, as its shadow_2D call does today.
inline half3 shadow_spot_rim(in ShaderEntity light, in float3 P, min16uint2 pixel = 0)
{
	float2 atlas_uv;
	float4 uv_clamping;
	float z;
	[branch]
	if (!gg_spot_rim_shadow_coords(light, P, atlas_uv, uv_clamping, z))
		return 1;
	return sample_shadow(atlas_uv, z, uv_clamping, light.GetRadius(), pixel);
}

inline half3 shadow_cube(in ShaderEntity light, in float3 Lunnormalized, min16uint2 pixel = 0)
{
	const float remapped_distance = light.GetCubemapDepthRemapNear() + light.GetCubemapDepthRemapFar() / (max(max(abs(Lunnormalized.x), abs(Lunnormalized.y)), abs(Lunnormalized.z)) * 0.989); // little bias to avoid artifact
	const float3 uv_slice = cubemap_to_uv(-Lunnormalized);
	float2 shadow_uv = uv_slice.xy;
	shadow_uv.x += uv_slice.z;
	shadow_uv = mad(shadow_uv, light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw);
	return sample_shadow(shadow_uv, remapped_distance, shadow_border_clamp(light, uv_slice.z), light.GetRadius(), pixel);
}

#else

inline half3 sample_shadow(float2 uv, float cmp, min16uint2 pixel)
{
	Texture2D<half4> texture_shadowatlas = bindless_textures_half4[descriptor_index(GetFrame().texture_shadowatlas_index)];
	half3 shadow = texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp).r;

#ifndef DISABLE_SOFT_SHADOWMAP
	// sample along a rectangle pattern around center:
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(-1, -1)).r;
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(-1, 0)).r;
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(-1, 1)).r;
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(0, -1)).r;
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(0, 1)).r;
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(1, -1)).r;
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(1, 0)).r;
	shadow.x += texture_shadowatlas.SampleCmpLevelZero(sampler_cmp_depth, uv, cmp, int2(1, 1)).r;
	shadow = shadow.xxx / 9.0;
#endif // DISABLE_SOFT_SHADOWMAP

#ifndef DISABLE_TRANSPARENT_SHADOWMAP
	Texture2D<half4> texture_shadowatlas_transparent = bindless_textures_half4[descriptor_index(GetFrame().texture_shadowatlas_transparent_index)];
	half4 transparent_shadow = texture_shadowatlas_transparent.SampleLevel(sampler_linear_clamp, uv, 0);
#ifdef TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
	if (transparent_shadow.a > cmp)
#endif // TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
	{
		shadow *= transparent_shadow.rgb;
	}
#endif //DISABLE_TRANSPARENT_SHADOWMAP

	return shadow;
}

// This is used to clamp the uvs to last texel center to avoid sampling on the border and overfiltering into a different shadow
inline void shadow_border_shrink(in ShaderEntity light, inout float2 shadow_uv)
{
	const float2 shadow_resolution = light.shadowAtlasMulAdd.xy * GetFrame().shadow_atlas_resolution;
#ifdef DISABLE_SOFT_SHADOWMAP
	const float border_size = 0.5;
#else
	const float border_size = 1.5;
#endif // DISABLE_SOFT_SHADOWMAP
	shadow_uv = clamp(shadow_uv * shadow_resolution, border_size, shadow_resolution - border_size) / shadow_resolution;
}

inline half3 shadow_2D(in ShaderEntity light, in float z, in float2 shadow_uv, in uint cascade, in min16uint2 pixel = 0)
{
	shadow_border_shrink(light, shadow_uv);
	shadow_uv.x += cascade;
	shadow_uv = mad(shadow_uv, light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw);
	return sample_shadow(shadow_uv, z, pixel);
}

inline half3 shadow_cube(in ShaderEntity light, in float3 Lunnormalized, in min16uint2 pixel = 0)
{
	const float remapped_distance = light.GetCubemapDepthRemapNear() + light.GetCubemapDepthRemapFar() / (max(max(abs(Lunnormalized.x), abs(Lunnormalized.y)), abs(Lunnormalized.z)) * 0.989); // little bias to avoid artifact
	const float3 uv_slice = cubemap_to_uv(-Lunnormalized);
	float2 shadow_uv = uv_slice.xy;
	shadow_border_shrink(light, shadow_uv);
	shadow_uv.x += uv_slice.z;
	shadow_uv = mad(shadow_uv, light.shadowAtlasMulAdd.xy, light.shadowAtlasMulAdd.zw);
	return sample_shadow(shadow_uv, remapped_distance, pixel);
}

#endif // SHADOW_SAMPLING_DISK

inline half shadow_2D_volumetricclouds(float3 P)
{
	// Project into shadow map space (no need to divide by .w because ortho projection!):
	float3 shadow_pos = mul(GetFrame().cloudShadowLightSpaceMatrix, float4(P, 1)).xyz;
	float3 shadow_uv = clipspace_to_uv(shadow_pos);
	
	[branch]
	if (is_saturated(shadow_uv))
	{
		float cloudShadowSampleZ = shadow_pos.z;

		Texture2D<half4> texture_volumetricclouds_shadow = bindless_textures_half4[descriptor_index(GetFrame().texture_volumetricclouds_shadow_index)];
		half3 cloudShadowData = texture_volumetricclouds_shadow.SampleLevel(sampler_linear_clamp, shadow_uv.xy, 0.0).rgb;

		half sampleDepthKm = saturate(1.0 - cloudShadowSampleZ) * GetFrame().cloudShadowFarPlaneKm;
		
		half opticalDepth = cloudShadowData.g * (max(0.0, cloudShadowData.r - sampleDepthKm) * SKY_UNIT_TO_M);
		opticalDepth = min(cloudShadowData.b, opticalDepth);

		half transmittance = saturate(exp(-opticalDepth));
		return transmittance;
	}

	return 1.0;
}

// Sample light and furthest cascade for large mediums (volumetrics)
// Used with SkyAtmosphere and Volumetric Clouds
inline bool furthest_cascade_volumetrics(inout ShaderEntity light, inout uint furthestCascade)
{
	light = load_entity(lights().first_item() + GetWeather().most_important_light_index);
	furthestCascade = light.GetShadowCascadeCount() - 1;
	
	if (!light.IsStaticLight() && light.IsCastingShadow() && furthestCascade >= 0)
	{
		// We consider this light useless if it is static, is not casting shadow and if there are no available cascades
		return true;
	}
	
	return false;
}

static const float rain_blocker_head_size = 1;
static const float rain_blocker_head_size_sq = rain_blocker_head_size * rain_blocker_head_size;

// Checks whether position is below or above rain blocker
//	true: below
//	false: above
inline bool rain_blocker_check(in float3 P)
{
	// Check ocean blocker:
	const ShaderOcean ocean = GetWeather().ocean;
	if (ocean.texture_displacementmap >= 0)
	{
		Texture2D displacementmap = bindless_textures[descriptor_index(ocean.texture_displacementmap)];
		float2 ocean_uv = P.xz * ocean.patch_size_rcp;
		float3 displacement = displacementmap.SampleLevel(sampler_linear_wrap, ocean_uv, 0).xzy;
		float water_height = ocean.water_height + displacement.y;
		if (P.y < water_height)
		{
			return true;
		}
	}

	// Before checking blocker shadow map, check "head" blocker:
	if(P.y < GetCamera().position.y + rain_blocker_head_size)
	{
		float2 diff = GetCamera().position.xz - P.xz;
		float distsq = dot(diff, diff);
		if(distsq < rain_blocker_head_size_sq)
			return true;
	}

	[branch]
	if (GetFrame().texture_shadowatlas_index < 0 || !any(GetFrame().rain_blocker_mad))
		return false;
		
	Texture2D texture_shadowatlas = bindless_textures[descriptor_index(GetFrame().texture_shadowatlas_index)];
	float3 shadow_pos = mul(GetFrame().rain_blocker_matrix, float4(P, 1)).xyz;
	float3 shadow_uv = clipspace_to_uv(shadow_pos);
	if (is_saturated(shadow_uv))
	{
		shadow_uv.xy = mad(shadow_uv.xy, GetFrame().rain_blocker_mad.xy, GetFrame().rain_blocker_mad.zw);
		float shadow = texture_shadowatlas.SampleLevel(sampler_point_clamp, shadow_uv.xy, 0).r;

		if(shadow > shadow_pos.z)
		{
			return true;
		}
		
	}
	return false;
}

// Same as above but using previous frame's values
inline bool rain_blocker_check_prev(in float3 P)
{
	// Check ocean blocker:
	const ShaderOcean ocean = GetWeather().ocean;
	if (ocean.texture_displacementmap >= 0)
	{
		Texture2D displacementmap = bindless_textures[descriptor_index(ocean.texture_displacementmap)];
		float2 ocean_uv = P.xz * ocean.patch_size_rcp;
		float3 displacement = displacementmap.SampleLevel(sampler_linear_wrap, ocean_uv, 0).xzy;
		float water_height = ocean.water_height + displacement.y;
		if (P.y < water_height)
		{
			return true;
		}
	}
	
	// Before checking blocker shadow map, check "head" blocker:
	if(P.y < GetCamera().position.y + rain_blocker_head_size)
	{
		float2 diff = GetCamera().position.xz - P.xz;
		float distsq = dot(diff, diff);
		if(distsq < rain_blocker_head_size_sq)
			return true;
	}
		
	[branch]
	if (GetFrame().texture_shadowatlas_index < 0 || !any(GetFrame().rain_blocker_mad_prev))
		return false;
		
	Texture2D texture_shadowatlas = bindless_textures[descriptor_index(GetFrame().texture_shadowatlas_index)];
	float3 shadow_pos = mul(GetFrame().rain_blocker_matrix_prev, float4(P, 1)).xyz;
	float3 shadow_uv = clipspace_to_uv(shadow_pos);
	if (is_saturated(shadow_uv))
	{
		shadow_uv.xy = mad(shadow_uv.xy, GetFrame().rain_blocker_mad_prev.xy, GetFrame().rain_blocker_mad_prev.zw);
		float shadow = texture_shadowatlas.SampleLevel(sampler_point_clamp, shadow_uv.xy, 0).r;

		if(shadow > shadow_pos.z)
		{
			return true;
		}
		
	}
	return false;
}

#endif // WI_SHADOW_HF
