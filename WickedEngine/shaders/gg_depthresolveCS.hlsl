#include "globals.hlsli"

// GGMAX 3.185: texture_depth and texture_lineardepth (5 mips each) from the depth buffer the prepass has just drawn, as DX11 does it.
// visibility_resolveCS makes the same two textures from the primitive ID image: it loads the triangle of every pixel and intersects it
// again. That needs the prepass to write two more full screen images (the IDs, and GameGuru's depth carrier for draws without an ID).
// Same mips: the top left pixel of each cell.
Texture2D<float> input_depth : register(t0);

RWTexture2D<float> output_depth_mip0 : register(u3);
RWTexture2D<float> output_depth_mip1 : register(u4);
RWTexture2D<float> output_depth_mip2 : register(u5);
RWTexture2D<float> output_depth_mip3 : register(u6);
RWTexture2D<float> output_depth_mip4 : register(u7);

RWTexture2D<float> output_lineardepth_mip0 : register(u8);
RWTexture2D<float> output_lineardepth_mip1 : register(u9);
RWTexture2D<float> output_lineardepth_mip2 : register(u10);
RWTexture2D<float> output_lineardepth_mip3 : register(u11);
RWTexture2D<float> output_lineardepth_mip4 : register(u12);

[numthreads(8, 8, 1)]
void main(uint3 DTid : SV_DispatchThreadID)
{
	const uint2 pixel = DTid.xy;
	if (any(pixel >= GetCamera().internal_resolution))
		return;
	const float depth = input_depth[pixel];
	const float lineardepth = compute_lineardepth(depth) * GetCamera().z_far_rcp;
	output_depth_mip0[pixel] = depth;
	output_lineardepth_mip0[pixel] = lineardepth;
	if (any(pixel & 1)) return;
	output_depth_mip1[pixel >> 1] = depth;
	output_lineardepth_mip1[pixel >> 1] = lineardepth;
	if (any(pixel & 3)) return;
	output_depth_mip2[pixel >> 2] = depth;
	output_lineardepth_mip2[pixel >> 2] = lineardepth;
	if (any(pixel & 7)) return;
	output_depth_mip3[pixel >> 3] = depth;
	output_lineardepth_mip3[pixel >> 3] = lineardepth;
	if (any(pixel & 15)) return;
	output_depth_mip4[pixel >> 4] = depth;
	output_lineardepth_mip4[pixel >> 4] = lineardepth;
}
