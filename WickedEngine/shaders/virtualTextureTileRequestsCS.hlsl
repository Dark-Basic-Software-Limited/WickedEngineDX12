#include "globals.hlsli"
#include "ShaderInterop_Renderer.h"

PUSHCONSTANT(push, VirtualTextureTileRequestsPush);

// GGMAX 3.184: a group covers 16 x 16 pages, so every cell of LOD 2, 3 and 4 lies inside ONE group: the group works its minimum out in
// shared memory and stores it, no atomics. LOD 5 and up take one atomic min per group. Stock did an atomic min per LOD per THREAD, all
// aimed at the few words of the top LODs: 1.2 ms per round trip for 9 near chunks on a RX 6500 XT, against 0.1.
// Same values: the minimum of the same pages (requests are 0xFF at most, the cleared value).
groupshared uint gg_min[64];

[numthreads(8, 8, 1)]
void main(uint3 DTid : SV_DispatchThreadID, uint3 GTid : SV_GroupThreadID, uint groupIndex : SV_GroupIndex)
{
	const bool in_range = DTid.x < push.width / 2 && DTid.y < push.height / 2;
	RWByteAddressBuffer requestBuffer = bindless_rwbuffers[descriptor_index(push.requestBufferRW)];

	uint page_count = 0;
	uint lod_offsets[10];
	for (uint i = 0; i < push.lodCount; ++i)
	{
		const uint l_width = max(1u, push.width >> i);
		const uint l_height = max(1u, push.height >> i);
		lod_offsets[i] = page_count;
		page_count += l_width * l_height;
	}

	uint page_request = 0xFFFFFFFF;
	if (in_range)
	{
		RWTexture2D<uint> feedbackTexture = bindless_rwtextures_uint[descriptor_index(push.feedbackTextureRW)]; // this is not written, but we keep it in UAV state intentionally
		const uint4 page_requests = uint4(
			feedbackTexture[DTid.xy * 2 + uint2(0, 0)],
			feedbackTexture[DTid.xy * 2 + uint2(1, 0)],
			feedbackTexture[DTid.xy * 2 + uint2(0, 1)],
			feedbackTexture[DTid.xy * 2 + uint2(1, 1)]
		);

		const uint x = DTid.x * 2;
		const uint y = DTid.y * 2;

		// LOD0
		requestBuffer.Store(((x + 0) + (y + 0) * push.width) * sizeof(uint), page_requests.x);
		requestBuffer.Store(((x + 1) + (y + 0) * push.width) * sizeof(uint), page_requests.y);
		requestBuffer.Store(((x + 0) + (y + 1) * push.width) * sizeof(uint), page_requests.z);
		requestBuffer.Store(((x + 1) + (y + 1) * push.width) * sizeof(uint), page_requests.w);

		page_request = min(page_requests.x, min(page_requests.y, min(page_requests.z, page_requests.w)));

		// LOD1
		requestBuffer.Store((lod_offsets[1] + DTid.x + DTid.y * (push.width >> 1)) * sizeof(uint), page_request);
	}
	gg_min[groupIndex] = page_request;

	// LOD2, 3, 4: the cell's first thread folds the four cells of the LOD below
	[unroll]
	for (uint lod = 2; lod <= 4; ++lod)
	{
		GroupMemoryBarrierWithGroupSync();
		const uint cell = 1u << (lod - 1);	// this LOD's cell, in threads
		const uint half_cell = cell / 2;
		if ((GTid.x % cell) == 0 && (GTid.y % cell) == 0)
		{
			const uint m = min(
				min(gg_min[groupIndex], gg_min[groupIndex + half_cell]),
				min(gg_min[groupIndex + half_cell * 8], gg_min[groupIndex + half_cell * 9])
			);
			gg_min[groupIndex] = m;
			if (in_range && lod < push.lodCount)
			{
				const uint l_width = max(1u, push.width >> lod);
				requestBuffer.Store((lod_offsets[lod] + ((DTid.x * 2) >> lod) + ((DTid.y * 2) >> lod) * l_width) * sizeof(uint), m);
			}
		}
	}

	// LOD5 -> LOD MAX: other groups share these cells
	if (groupIndex == 0 && in_range)
	{
		for (uint top = 5; top < push.lodCount; ++top)
		{
			const uint l_width = max(1u, push.width >> top);
			requestBuffer.InterlockedMin((lod_offsets[top] + ((DTid.x * 2) >> top) + ((DTid.y * 2) >> top) * l_width) * sizeof(uint), gg_min[0]);
		}
	}
}
