#ifndef WI_SKY_HF
#define WI_SKY_HF
#include "globals.hlsli"
#include "skyAtmosphere.hlsli"
#include "fogHF.hlsli"

// Custom Atmosphere based on: https://www.shadertoy.com/view/Ml2cWG
// Cloud noise based on: https://www.shadertoy.com/view/4tdSWr

float3 AccurateAtmosphericScattering(float2 pixelPosition, float3 rayOrigin, float3 rayDirection, float3 sunDirection, float3 sunColor,
	bool enableSun, bool darkMode, bool stationary, bool highQuality, bool perPixelNoise, bool receiveShadow)
{
    AtmosphereParameters atmosphere = GetWeather().atmosphere;

	// We get compiler warnings: "floating point division by zero" when stationary is true, but it gets handled by GetCameraPlanetPos anyway
    float3 skyRelativePosition = stationary ? float3(0.00001, 0.00001, 0.00001) : rayOrigin;
	
    float3 worldPosition = GetCameraPlanetPos(atmosphere, skyRelativePosition);
    float3 worldDirection = rayDirection;

    float viewHeight = length(worldPosition);

    float3 luminance = 0;

	// Switch to high quality when above atmosphere layer, if high quality is not already enabled:
	if (viewHeight < atmosphere.topRadius && !highQuality)
    {
        float2 uv;
        float3 upVector = normalize(worldPosition);
        float viewZenithCosAngle = dot(worldDirection, upVector);

        float3 sideVector = normalize(cross(upVector, worldDirection)); // Assumes non parallel vectors
        float3 forwardVector = normalize(cross(sideVector, upVector)); // Aligns toward the sun light but perpendicular to up vector
        float2 lightOnPlane = float2(dot(sunDirection, forwardVector), dot(sunDirection, sideVector));
        lightOnPlane = normalize(lightOnPlane);
        float lightViewCosAngle = lightOnPlane.x;

        bool intersectGround = RaySphereIntersectNearest(worldPosition, worldDirection, float3(0, 0, 0), atmosphere.bottomRadius) >= 0.0f;

        SkyViewLutParamsToUv(atmosphere, intersectGround, viewZenithCosAngle, lightViewCosAngle, viewHeight, uv);

		luminance = texture_skyviewlut.SampleLevel(sampler_linear_clamp, uv, 0).rgb;
	}
    else
    {
        // Move to top atmosphere as the starting point for ray marching.
		// This is critical to be after the above to not disrupt above atmosphere tests and voxel selection.
		if (MoveToTopAtmosphere(worldPosition, worldDirection, atmosphere.topRadius))
		{
			// Apply the start offset after moving to the top of atmosphere to avoid black pixels
			worldPosition += worldDirection * AP_START_OFFSET_KM;

			float3 sunIlluminance = sunColor;

			const float tDepth = 0.0;
			const float sampleCountIni = 0.0;
			const bool variableSampleCount = true;
			const bool opaque = false;
			const bool ground = false;
			const bool mieRayPhase = true;
			const bool multiScatteringApprox = true;
			const bool volumetricCloudShadow = receiveShadow;
			const bool opaqueShadow = receiveShadow;
			SingleScatteringResult ss = IntegrateScatteredLuminance(
				atmosphere, pixelPosition, worldPosition, worldDirection, sunDirection, sunIlluminance, tDepth, sampleCountIni, variableSampleCount,
				perPixelNoise, opaque, ground, mieRayPhase, multiScatteringApprox, volumetricCloudShadow, opaqueShadow, texture_transmittancelut, texture_multiscatteringlut);

			luminance = ss.L;
		}
    }

    float3 totalColor = 0;

    if (enableSun)
    {
        float3 sunIlluminance = sunColor;
		totalColor = luminance + GetSunLuminance(worldPosition, worldDirection, sunDirection, sunIlluminance, atmosphere, texture_transmittancelut);
	}
    else
    {
        totalColor = luminance; // We cant really seperate mie from luminance due to precomputation, todo?
    }

    if (darkMode)
    {
        // GGREDUCED 1.56: sunColor arrives with intensity pre-applied (GetSunColor) in this
        // engine, making the light-shaft sun mask ~sunEnergy x hotter than the DX11-era code
        // (which fed the raw light color here). Normalize to unit peak: hue preserved, DX11
        // mask magnitude restored, and a dim (dusk/night) sun still darkens the mask.
        float3 sunColorNorm = sunColor / max(max(sunColor.r, max(sunColor.g, sunColor.b)), 1.0);
        totalColor = max(pow(saturate(dot(sunDirection, rayDirection)), 64) * sunColorNorm, 0) * luminance * 1.0;
    }

	if (GetFrame().options & OPTION_BIT_HEIGHT_FOG)
	{
		const float3 planet_center = atmosphere.planetCenter * SKY_UNIT_TO_M;
		const float bottom_radius = atmosphere.bottomRadius * SKY_UNIT_TO_M;
		const float top_radius = bottom_radius + GetWeather().fog.height_end;
		float dist = RaySphereIntersectNearest(rayOrigin, rayDirection, planet_center, top_radius);

		if(dist >= 0)
		{
			// Offset origin with fog start value.
			// We can't do this with normal distance due to infinite distance.
			const float3 offsetO = rayOrigin + rayDirection * GetWeather().fog.start;
			float4 fog = GetFog(dist, offsetO, rayDirection);
			if (fog.a > 0) // this check avoids switching to fully fogged above fog level camera at zero density
			{
				if (length(rayOrigin - planet_center) > top_radius) // check if we are above fog height sphere
				{
					// hack: flip fog when camera is above
					fog.a = 1 - fog.a; // this only supports non-premultiplied fog
				}
				totalColor = lerp(totalColor, fog.rgb, fog.a); // non-premultiplied fog
			}
		}
	}

    return totalColor;
}

// GGMAX 3.181: DX11's plain sky (its engine fork's skyHF.hlsli, CustomAtmosphericScattering), which upstream dropped for a two-colour lerp. GG shows it
// whenever a level has no simulated sky and no sky box: Sky = None, and every level stamped LOW. sunColor = the light's colour WITHOUT intensity.
float3 GG_CustomAtmosphericScattering(float3 V, float3 sunDirection, float3 sunColor, bool sun_enabled, bool dark_enabled)
{
	const bool sunPresent = any(sunColor);
	const bool sunDisc = sun_enabled && sunPresent;

	const float zenith = V.y; // how much is above (0: horizon, 1: directly above)
	const float sunScatter = saturate(sunDirection.y + 0.1f); // even with the sun at the horizon some light still scatters

	const float atmosphereDensity = 0.5; // + DX11's fogHeightSky, which GG never set (0)
	const float zenithDensity = atmosphereDensity / pow(max(0.000001f, zenith), 0.75f);
	const float sunScatterDensity = atmosphereDensity / pow(max(0.000001f, sunScatter), 0.75f);

	const float3 aberration = float3(0.39, 0.57, 1.0); // the chromatic aberration effect on the horizon-zenith fade line
	const float3 skyAbsorption = saturate(exp2(aberration * -zenithDensity) * 2.0f); // gradient on horizon
	const float3 sunAbsorption = sunPresent ? saturate(sunColor * exp2(aberration * -sunScatterDensity) * 2.0f) : 1; // gradient of sun when it's getting below horizon

	const float sunAmount = distance(V, sunDirection); // sun falloff decreasing from mid point
	const float rayleigh = sunPresent ? 1.0 + pow(1.0 - saturate(sunAmount), 2.0) * PI * 0.5 : 1;
	const float mie_disk = saturate(1.0 - pow(max(sunAmount, 0.000001f), 0.1));
	const float3 mie = mie_disk * mie_disk * (3.0 - 2.0 * mie_disk) * 2.0 * PI * sunAbsorption;

	float3 totalColor = lerp(float3(GetHorizonColor()), float3(GetZenithColor()) * zenithDensity * rayleigh, skyAbsorption);
	totalColor = lerp(totalColor * skyAbsorption, totalColor, sunScatter); // when sun goes below horizon, absorb sky color
	if (sunDisc)
	{
		totalColor += smoothstep(0.03, 0.026, sunAmount) * sunColor * 50.0 * skyAbsorption; // sun disc
		totalColor += mie;
	}
	totalColor *= (sunAbsorption + length(sunAbsorption)) * 0.5f; // when sun goes below horizon, fade out whole sky
	totalColor *= 0.25; // exposure level

	if (dark_enabled)
	{
		totalColor = max(pow(saturate(dot(sunDirection, V)), 64) * sunColor, 0) * skyAbsorption;
	}
	return totalColor;
}

// Returns sky color modulated by the sun and clouds
//	pixel	: screen pixel position
//	V		: view direction
float3 GetDynamicSkyColor(in float2 pixel, in float3 V, bool sun_enabled = true, bool dark_enabled = false, bool stationary = false, bool highQuality = false, bool perPixelNoise = false, bool receiveShadow = false)
{
    float3 sky = 0;

    if (GetFrame().options & OPTION_BIT_REALISTIC_SKY)
    {
        sky = AccurateAtmosphericScattering
        (
			pixel,
            GetCamera().position,       // Ray origin
            V,                          // Ray direction
			GetSunDirection(),          // Position of the sun
			GetSunColor(),              // Sun Color
            sun_enabled,                // Use sun and total
            dark_enabled,               // Enable dark mode for light shafts etc.
            stationary,					// Fixed position for ambient and environment capture.
			highQuality,				// Skip color lookup from lut
			perPixelNoise,				// Vary sampling position with TAA
			receiveShadow				// Atmosphere to use pre-rendered shadow data
        );
    }
    else
    {
		sky = GG_CustomAtmosphericScattering(V, GetSunDirection(), GG_GetSunColorRaw(), sun_enabled, dark_enabled); // GGMAX 3.181 (dark_enabled: the light shafts sun mask, 1.56)
    }

	sky *= GetWeather().sky_exposure;

    return sky;
}
float3 GetDynamicSkyColor(in float3 V, bool sun_enabled = true, bool dark_enabled = false, bool stationary = false)
{
	return GetDynamicSkyColor(float2(0.0f, 0.0f), V, sun_enabled, dark_enabled, stationary, false, false, false);
}

float3 GetStaticSkyColor(in float3 V)
{
	ShaderWeather weather = GetWeather();
	float2x2 rot = float2x2(
		weather.sky_rotation_cos, -weather.sky_rotation_sin,
		weather.sky_rotation_sin, weather.sky_rotation_cos
	);
	V.xz = mul(V.xz, rot);

	float3 sky = 0;
	if (GetFrame().options & OPTION_BIT_STATIC_SKY_SPHEREMAP)
	{
		float2 uv = (float2(-atan2(V.z, V.x) / PI, -V.y) + 1.0) * 0.5;
		sky = bindless_textures[descriptor_index(GetScene().globalenvmap)].SampleLevel(sampler_linear_clamp, uv, 0).rgb;
	}
	else
	{
		sky = bindless_cubemaps[descriptor_index(GetScene().globalenvmap)].SampleLevel(sampler_linear_clamp, V, 0).rgb;

	}
	
	sky *= GetWeather().sky_exposure;

	return sky;
}


#endif // WI_SKY_HF
