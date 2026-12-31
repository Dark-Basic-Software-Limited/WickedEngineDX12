#include "globals.hlsli"
#include "ShaderInterop_Postprocess.h"
// GGMAX 3.179: where on screen is the water visible? Every second pixel: the view ray meets the water plane before the scene depth
// (a point under water + wave height, or sky below the horizon). Out: 4 uints, all "max" so that a cleared (0) buffer is empty:
// width - minX, height - minY, maxX + 1, maxY + 1 (pixels). Read back by RenderPath3D (gg_UpdateReflectionCrop).

PUSHCONSTANT(push, GGReflectionBounds);

groupshared uint4 gs;

[numthreads(8, 8, 1)]
void main(uint3 DTid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
	if (gi == 0) gs = 0;
	GroupMemoryBarrierWithGroupSync();

	const uint2 pixel = DTid.xy * 2;
	if (all(pixel < push.resolution))
	{
		const float2 uv = (pixel + 0.5) / float2(push.resolution);
		const float depth = texture_depth[pixel];
		const float3 far_pos = reconstruct_position(uv, 0.000001);
		bool water;
		if (depth == 0)
		{
			water = normalize(far_pos - GetCamera().position).y < 0.01;
		}
		else
		{
			water = reconstruct_position(uv, depth).y < push.water_height + push.wave_height;
		}
		if (water)
		{
			InterlockedMax(gs.x, push.resolution.x - pixel.x);
			InterlockedMax(gs.y, push.resolution.y - pixel.y);
			InterlockedMax(gs.z, pixel.x + 2);
			InterlockedMax(gs.w, pixel.y + 2);
		}
	}

	GroupMemoryBarrierWithGroupSync();
	if (gi == 0 && gs.z > 0)
	{
		RWByteAddressBuffer output = bindless_rwbuffers[descriptor_index(push.output)];
		output.InterlockedMax(0, gs.x);
		output.InterlockedMax(4, gs.y);
		output.InterlockedMax(8, gs.z);
		output.InterlockedMax(12, gs.w);
	}
}
