#ifndef WI_OBJECTSHADER_HF
#define WI_OBJECTSHADER_HF

// GGMAX 3.184: LEAN OBJECT PIXEL SHADER (opaque and transparent). A GPU reserves registers for the worst path through a shader, also for paths no pixel takes, so
// every feature compiled in slows every pixel. GameGuru MAX never turns these on: ray traced / screen space shadows and diffuse, surfel GI,
// VXGI, DDGI, SSR, SSGI, capsule shadows, rectangle lights. The gg_debugvis views (SET_TANGENTVIS) cost the same way.
// Comment GG_LEAN_OBJECT out before using any of those features, define GG_OBJECT_DEBUGVIS for the debug views, and rebuild the shaders.
#define GG_LEAN_OBJECT
//#define GG_OBJECT_DEBUGVIS

#ifdef GG_OBJECT_DEBUGVIS
#define GG_DEBUGVIS (GetFrame().gg_debugvis)
#else
#define GG_DEBUGVIS 0
#endif // GG_OBJECT_DEBUGVIS

#ifdef TRANSPARENT
#define TRANSPARENT_SHADOWMAP_SECONDARY_DEPTH_CHECK
#else
#ifndef GG_LEAN_OBJECT
#define SHADOW_MASK_ENABLED
#endif // GG_LEAN_OBJECT
#endif // TRANSPARENT

#if !defined(TRANSPARENT) && !defined(PREPASS) && !defined(ENVMAPRENDERING)
#define DISABLE_ALPHATEST
#endif // !defined(TRANSPARENT) && !defined(PREPASS) && !defined(ENVMAPRENDERING)

// ★★★ GGMAX 3.34: SUPER QUICK OBJECTS - a three-rung ladder of opaque pixel shaders.
//
// The 3.31 version of Super Quick only collapsed exotic material permutations onto base PBR, and
// on a scene whose materials are all already PBR that is a no-op - which is exactly what Lee
// measured on the AMD card: the tickbox did nothing. This is the real thing.
//
// The rungs are chosen so that the STEPS BETWEEN THEM are the measurement. Each one removes a
// different suspect, so the delta between two rungs attributes the cost to a named cause:
//
//   GG_SQ_FLAT     no texture fetch of any kind. Base colour comes from the vertex/material
//                  colour (already an interpolant), lit by one cube-mip ambient lookup and one
//                  N.L against the sun constant. This is the FLOOR - what it costs to put these
//                  polygons on screen at all. Whatever Opaque Scene still costs here is NOT
//                  pixel shading, and no shader edit will ever reach it.
//   GG_SQ_AMBIENT  + the albedo texture. FLAT -> AMBIENT is therefore the price of texture
//                  bandwidth and filtering, isolated from everything else.
//   GG_SQ_LIT      + tiled lighting and shadow sampling. AMBIENT -> LIT is the price of the
//                  lights. Still no normal map, no ORM, no emissive/specular/occlusion maps, no
//                  decals, no SSAO/SSR/SSGI, no lightmap, no rim, no saturation matrix - so
//                  LIT -> off is the price of all the remaining per-pixel material work.
//
// ★ Only the OPAQUE MAIN pass is touched, and only the PIXEL shader. The vertex shader is left
// bit-identical to stock on purpose: RENDERPASS_MAIN runs depth-test EQUAL against the Z-prepass
// (DSSTYPE_DEPTHREADEQUAL, ComparisonFunc::EQUAL), so the two passes' vertex maths is a
// correctness contract - a differently-scheduled position moves the vertex in world space and the
// colour fragment then fails the equality test, leaving an unwritten gbuffer that reads BLACK.
// That failure has already been paid for once in this port. Do not "optimise" the VS here.
//
// ⚠ Note DISABLE_ALPHATEST is already in force above for this pass: the prepass did the alpha
// cutout and EQUAL depth means MAIN can only shade pixels the prepass kept. So the opaque main
// shader has no cutout to preserve and needs no albedo fetch for one - which is what makes a
// genuinely zero-texture rung possible at all.
#if defined(GG_SQ_FLAT) || defined(GG_SQ_AMBIENT) || defined(GG_SQ_LIT)
#define GG_SUPERQUICK
#endif

#ifdef PLANARREFLECTION
#define DISABLE_ENVMAPS
#define DISABLE_VOXELGI
#endif // PLANARREFLECTION

#ifdef WATER
#define DISABLE_ENVMAPS
#define DISABLE_VOXELGI
#endif // WATER

//#define LIGHTMAP_QUALITY_BICUBIC

#ifdef DISABLE_ALPHATEST
#define EARLY_DEPTH_STENCIL
#endif // DISABLE_ALPHATEST

#ifdef EARLY_DEPTH_STENCIL
#define SVT_FEEDBACK
#endif // EARLY_DEPTH_STENCIL

#ifdef TERRAINBLENDED
#define TEXTURE_SLOT_NONUNIFORM
#endif // TERRAINBLENDED

// ⚠ GGMAX 3.35c: the Super Quick layout must NOT disable sparse virtual texturing.
//
// DISABLE_SVT is not cosmetic - ShaderInterop_Renderer.h uses it to choose between SampleVirtual
// (which resolves through the residency map) and a plain tex.Sample. For a genuinely sparse
// material the plain sample reads the physical TILE ATLAS with virtual UVs, which is not a blurrier
// picture, it is the wrong texels. The Super Quick rungs sample albedo, so they need the real path.
//
// GGMAX 3.127: nor may the env probe capture (envMapPS). With DISABLE_SVT every near-ring terrain chunk in a
// probe sampled its whole 16384x12288 tile atlas squashed over the chunk (texMulAdd 1,1,0,0) - a mosaic of
// foreign tiles in every probe, the corrupt patches on reflective objects. ENVMAPRENDERING never gets
// SVT_FEEDBACK (no early depth), so the probe reads whatever is resident, at the coarsest resident mip where
// the main view has not asked for more - DX11's probe shader walked the page table the same way. Pixel
// shader only: envMapVS / vxgi_temporalCS also define ENVMAPRENDERING and SampleVirtual uses derivatives.
#if !defined(OBJECTSHADER_LAYOUT_COMMON) && !defined(OBJECTSHADER_LAYOUT_GG_SUPERQUICK) && !(defined(ENVMAPRENDERING) && defined(OBJECTSHADER_COMPILE_PS))
#define DISABLE_SVT
#endif // !OBJECTSHADER_LAYOUT_COMMON && !OBJECTSHADER_LAYOUT_GG_SUPERQUICK && !(ENVMAPRENDERING PS)

#include "globals.hlsli"
#include "brdf.hlsli"
#include "lightingHF.hlsli"
#include "skyAtmosphere.hlsli"
#include "fogHF.hlsli"
#include "ShaderInterop_SurfelGI.h"
#include "ShaderInterop_DDGI.h"
#include "shadingHF.hlsli"

// DEFINITIONS
//////////////////

PUSHCONSTANT(push, ObjectPushConstants);

#define GetMesh() (load_geometry(push.geometryIndex))
#define GetMaterial() (load_material(push.materialIndex))

//#define sampler_objectshader bindless_samplers[descriptor_index(GetMaterial().sampler_descriptor)]
#define sampler_objectshader bindless_samplers[descriptor_index(push.wrapSamplerIndex)] // This one loads it faster from push constant than the above that loads from material struct but it must be fed per draw call
#define sampler_objectshader_clamp bindless_samplers[descriptor_index(push.clampSamplerIndex)]

// Use these to compile this file as shader prototype:
//#define OBJECTSHADER_COMPILE_VS				- compile vertex shader prototype
//#define OBJECTSHADER_COMPILE_PS				- compile pixel shader prototype

// Use these to define the expected layout for the shader:
//#define OBJECTSHADER_LAYOUT_SHADOW			- layout for shadow pass
//#define OBJECTSHADER_LAYOUT_SHADOW_TEX		- layout for shadow pass and alpha test or transparency
//#define OBJECTSHADER_LAYOUT_PREPASS			- layout for prepass
//#define OBJECTSHADER_LAYOUT_PREPASS_TEX		- layout for prepass and alpha test or dithering
//#define OBJECTSHADER_LAYOUT_COMMON			- layout for common passes

// Use these to enable features for the shader:
//	(Some of these are enabled automatically with OBJECTSHADER_LAYOUT defines)
//#define OBJECTSHADER_USE_CLIPPLANE				- shader will be clipped according to camera clip planes
//#define OBJECTSHADER_USE_COLOR					- shader will use colors (material color, vertex color...)
//#define OBJECTSHADER_USE_DITHERING				- shader will use dithered transparency
//#define OBJECTSHADER_USE_UVSETS					- shader will sample textures with uv sets
//#define OBJECTSHADER_USE_NORMAL					- shader will use normals
//#define OBJECTSHADER_USE_TANGENT					- shader will use tangents, normal mapping
//#define OBJECTSHADER_USE_EMISSIVE					- shader will use emissive
//#define OBJECTSHADER_USE_RENDERTARGETARRAYINDEX	- shader will use dynamic render target slice selection
//#define OBJECTSHADER_USE_VIEWPORTARRAYINDEX		- shader will use dynamic viewport selection
//#define OBJECTSHADER_USE_NOCAMERA					- shader will not use camera space transform
//#define OBJECTSHADER_USE_INSTANCEINDEX			- shader will use instance ID
//#define OBJECTSHADER_USE_CAMERAINDEX				- shader will use camera ID
//#define OBJECTSHADER_USE_COMMON					- shader will use atlas, ambient occlusion, wetmap
//#define OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER	- shader will load vertex ID through provoking index buffer reordering


#ifdef OBJECTSHADER_LAYOUT_SHADOW
#define OBJECTSHADER_USE_CAMERAINDEX
#endif // OBJECTSHADER_LAYOUT_SHADOW

#ifdef OBJECTSHADER_LAYOUT_SHADOW_TEX
#define OBJECTSHADER_USE_INSTANCEINDEX
#define OBJECTSHADER_USE_UVSETS
#define OBJECTSHADER_USE_CAMERAINDEX
#endif // OBJECTSHADER_LAYOUT_SHADOW_TEX

#ifdef OBJECTSHADER_LAYOUT_PREPASS
#define PREPASS
#define OBJECTSHADER_USE_CLIPPLANE
#define OBJECTSHADER_USE_INSTANCEINDEX
#ifndef OBJECTSHADER_COMPILE_MS
#define OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER
#endif // OBJECTSHADER_COMPILE_MS
#endif // OBJECTSHADER_LAYOUT_SHADOW

#ifdef OBJECTSHADER_LAYOUT_PREPASS_TEX
#define PREPASS
#define OBJECTSHADER_USE_CLIPPLANE
#define OBJECTSHADER_USE_UVSETS
#define OBJECTSHADER_USE_DITHERING
#define OBJECTSHADER_USE_INSTANCEINDEX
#ifndef OBJECTSHADER_COMPILE_MS
#define OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER
#endif // OBJECTSHADER_COMPILE_MS
#endif // OBJECTSHADER_LAYOUT_SHADOW_TEX

// ★★★ GGMAX 3.35: the Super Quick layout - LAYOUT_COMMON minus TANGENT and minus COMMON.
//
// The 3.34 rungs cut the pixel shader down to almost nothing and measured the result: opaque
// object cost went 3.92 -> 2.39 ms, and the 2.39 that remained did NOT move when the pixel
// count was cut by 6.25x. The floor is vertex work and draw submission. But a pixel shader
// alone cannot reach it, because a PS input signature must be a SUBSET of the VS output -
// so as long as the cut-down pixel shaders kept LAYOUT_COMMON, the vertex shader still had
// to fetch, transform and EXPORT the tangent, the lightmap atlas UV, the vertex AO and the
// wetmap that none of them read.
//
// This layout drops those three interpolants (TANGENT float4, COMMON half2+float2 = 8
// components of ~25) and, through the 3.35 gating in VertexSurface::create, the four vertex
// fetches behind them. It is used by a matched VS/PS pair, so the signatures still agree.
//
// ★ OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER is kept deliberately, and it is the one thing in
// here that must not be dropped for speed. Upstream's own comment on it says the colour pass
// needs the same PRIMITIVE ORDER as the prepass or the depth comparison fails on Intel. The
// reorder is a dependent buffer load per vertex and it looks like an obvious saving; it is
// not, it is the thing that makes ComparisonFunc::EQUAL legal.
//
// ⚠ 3.35c correction: an earlier version of this comment said DISABLE_SVT here was "a saving
// rather than a hazard" and that texture streaming simply had no effect under Super Quick. Both
// halves were wrong. DISABLE_SVT switches the sampler off the residency-map path, which on a
// sparse material returns the WRONG TEXELS, and killing the streaming feedback made "Full"
// texture detail look worse than "Half". The layout is now explicitly exempted from DISABLE_SVT
// at the top of this file, and the feedback write is back.
#ifdef OBJECTSHADER_LAYOUT_GG_SUPERQUICK
#define OBJECTSHADER_USE_CLIPPLANE
#define OBJECTSHADER_USE_UVSETS
#define OBJECTSHADER_USE_COLOR
#define OBJECTSHADER_USE_NORMAL
#define OBJECTSHADER_USE_EMISSIVE
#define OBJECTSHADER_USE_INSTANCEINDEX
#ifndef OBJECTSHADER_COMPILE_MS
#define OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER // primitive order must match the prepass
#endif // OBJECTSHADER_COMPILE_MS
#endif // OBJECTSHADER_LAYOUT_GG_SUPERQUICK

#ifdef OBJECTSHADER_LAYOUT_COMMON
#define OBJECTSHADER_USE_CLIPPLANE
#define OBJECTSHADER_USE_UVSETS
#define OBJECTSHADER_USE_COLOR
#define OBJECTSHADER_USE_NORMAL
#define OBJECTSHADER_USE_TANGENT
#define OBJECTSHADER_USE_EMISSIVE
#define OBJECTSHADER_USE_INSTANCEINDEX
#define OBJECTSHADER_USE_COMMON
#ifndef OBJECTSHADER_COMPILE_MS
#define OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER // even though primitiveID is not exported, color pass required to have same primitive order on Intel GPU, otherwise depth mismatch occurs
#endif // OBJECTSHADER_COMPILE_MS
#endif // OBJECTSHADER_LAYOUT_COMMON

struct VertexInput
{
	uint vertexID : SV_VertexID;
	uint instanceID : SV_InstanceID;
	
#ifdef OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER
	uint GetPrimitiveID()
	{
		// For prepass the meshopt_generateProvokingIndexBuffer is used to emulate SV_PrimitiveID via provoking vertex
		return vertexID;
	}
#endif // OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER

	uint GetVertexID()
	{
#ifdef OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER
		// For prepass the meshopt_generateProvokingIndexBuffer is used to emulate SV_PrimitiveID via provoking vertex
		return bindless_buffers_uint[descriptor_index(GetMesh().ib_reorder)][vertexID];
#else
		return vertexID;
#endif // OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER
	}

	float4 GetPositionWind()
	{
		return bindless_buffers_float4[descriptor_index(GetMesh().vb_pos_wind)][GetVertexID()];
	}

	float4 GetUVSets()
	{
		[branch]
		if (GetMesh().vb_uvs < 0)
			return 0;
		return lerp(GetMesh().uv_range_min.xyxy, GetMesh().uv_range_max.xyxy, bindless_buffers_float4[descriptor_index(GetMesh().vb_uvs)][GetVertexID()]);
	}

	ShaderMeshInstancePointer GetInstancePointer()
	{
		if (push.instances >= 0)
			return bindless_buffers[descriptor_index(push.instances)].Load<ShaderMeshInstancePointer>(push.instance_offset + instanceID * sizeof(ShaderMeshInstancePointer));

		ShaderMeshInstancePointer poi;
		poi.init();
		return poi;
	}

	float2 GetAtlasUV()
	{
		[branch]
		if (GetMesh().vb_atl < 0)
			return 0;
		return bindless_buffers_float2[descriptor_index(GetMesh().vb_atl)][GetVertexID()];
	}

	half4 GetVertexColor()
	{
		[branch]
		if (GetMesh().vb_col < 0)
			return 1;
		return bindless_buffers_half4[descriptor_index(GetMesh().vb_col)][GetVertexID()];
	}
	
	float3 GetNormal()
	{
		[branch]
		if (GetMesh().vb_nor < 0)
			return 0;
		return bindless_buffers_float4[descriptor_index(GetMesh().vb_nor)][GetVertexID()].xyz;
	}

	float4 GetTangent()
	{
		[branch]
		if (GetMesh().vb_tan < 0)
			return 0;
		return bindless_buffers_float4[descriptor_index(GetMesh().vb_tan)][GetVertexID()];
	}

	ShaderMeshInstance GetInstance()
	{
		if (push.instances >= 0)
			return load_instance(GetInstancePointer().GetInstanceIndex());

		ShaderMeshInstance inst;
		inst.init();
		return inst;
	}

	half GetVertexAO()
	{
		[branch]
		if (GetInstance().vb_ao < 0)
			return 1;
		return bindless_buffers_half[NonUniformResourceIndex(descriptor_index(GetInstance().vb_ao))][GetVertexID()];
	}

	half GetWetmap()
	{
		//[branch]
		//if (GetInstance().vb_wetmap < 0)
		//	return 0;
		//return bindless_buffers_half[NonUniformResourceIndex(descriptor_index(GetInstance().vb_wetmap))][GetVertexID()];

		// There is something seriously bad with AMD driver's shader compiler as the above commented version works incorrectly and this works correctly but only for wetmap
		[branch]
		if (GetInstance().vb_wetmap >= 0 && !GetInstancePointer().IsNoWetmap()) // GGMAX 3.179
			return bindless_buffers_half[NonUniformResourceIndex(descriptor_index(GetInstance().vb_wetmap))][GetVertexID()];
		return 0;
	}
};


struct VertexSurface
{
	float4 position;
	float4 uvsets;
	float2 atlas;
	half4 color;
	float3 normal;
	float4 tangent;
	half ao;
	half wet;

	inline void create(in ShaderMaterial material, in VertexInput input)
	{
		float4 pos_wind = input.GetPositionWind();
		position = float4(pos_wind.xyz, 1);
		normal = input.GetNormal();
		color = half4(material.GetBaseColor() * input.GetInstance().GetColor());
		color.a *= half(1 - input.GetInstancePointer().GetDither());

		[branch]
		if (material.IsUsingVertexColors())
		{
			color *= input.GetVertexColor();
		}

		// ★★★ GGMAX 3.35d: skip the loads the Super Quick layout has nowhere to put.
		//
		// ★ Scoped to that ONE layout on purpose. The first version of this gated on
		// OBJECTSHADER_USE_COMMON, which also changed the Z-prepass and shadow vertex shaders - and
		// measured as exactly nothing (Prepass Objects 1.23-1.48 ms either way), because DXC was
		// already dead-code-eliminating loads whose results those layouts never export. A change
		// worth zero that alters one half of the depth-EQUAL contract, on hardware I cannot test,
		// is a bad trade. Here it is worth having only because I would rather not depend on DCE
		// surviving a future compiler for the one path that exists to be fast.
		//
		// Nothing in this block feeds `position`. The chain is
		//     GetPositionWind() -> mul(instance.transform) -> sample_wind
		// and SV_Position is `precise`, which is what already lets the prepass VS and the main VS -
		// two DIFFERENT compiled binaries - agree closely enough for ComparisonFunc::EQUAL.
#ifndef OBJECTSHADER_LAYOUT_GG_SUPERQUICK
		[branch]
		if (material.IsUsingVertexAO())
		{
			ao = input.GetVertexAO();
		}
		else
		{
			ao = 1;
		}
#else
		ao = 1;
#endif // !OBJECTSHADER_LAYOUT_GG_SUPERQUICK

		normal = mul(input.GetInstance().transformRaw.GetMatrixAdjoint(), normal);
		normal = any(normal) ? normalize(normal) : 0;

		// GGMAX 3.35d: the tangent is a float4 fetch plus an adjoint matrix multiply and a
		// normalize. The Super Quick layout has no TANGENT interpolant and no shader that reads one.
#ifndef OBJECTSHADER_LAYOUT_GG_SUPERQUICK
		tangent = input.GetTangent();
		tangent.xyz = mul(input.GetInstance().transformRaw.GetMatrixAdjoint(), tangent.xyz);
		tangent.xyz = any(tangent.xyz) ? normalize(tangent.xyz) : 0;
#else
		tangent = 0;
#endif // !OBJECTSHADER_LAYOUT_GG_SUPERQUICK

		uvsets = input.GetUVSets();
		uvsets.xy = mad(uvsets.xy, material.texMulAdd.xy, material.texMulAdd.zw);

		// GGMAX 3.35d: the lightmap atlas UV. Super Quick has no lightmapping.
#ifndef OBJECTSHADER_LAYOUT_GG_SUPERQUICK
		atlas = input.GetAtlasUV();
#else
		atlas = 0;
#endif // !OBJECTSHADER_LAYOUT_GG_SUPERQUICK

		position = mul(input.GetInstance().transform.GetMatrix(), position);

		// GGMAX 3.35d: the wetmap. Note GetWetmap carries an upstream comment about an AMD driver
		// miscompile, so the shape of the call is left exactly as it is - this only decides whether
		// it is reached.
#ifndef OBJECTSHADER_LAYOUT_GG_SUPERQUICK
		wet = input.GetWetmap();
#else
		wet = 0;
#endif // !OBJECTSHADER_LAYOUT_GG_SUPERQUICK

#ifndef DISABLE_WIND
		[branch]
		if (material.IsUsingWind())
		{
			// GGMAX 3.57 GG-scaled object wind; 3.58b per-material variant for entity trees.
			// pos_wind.xyz is still OBJECT space here (it is transformed at :404 into `position`),
			// which is what lets the height ramp be computed without a wind-weight vertex stream.
			const float ggMatWind = asfloat(material.userdata.x);
			float ggWeight = pos_wind.w;
			[branch]
			if (ggMatWind > 0)
			{
				ggWeight = gg_tree_wind_weight(pos_wind.y, input.GetInstance().transform.GetMatrix()[1][1]);
			}
			// GGMAX (Lee 11-05): the sway is per TREE now - looked up at the instance origin (see globals.hlsli)
			position.xyz += sample_wind_object(gg_instance_origin(input.GetInstance().transformRaw), ggWeight, gg_tree_wind_amplitude(ggMatWind));
		}
#endif // DISABLE_WIND
	}
};

struct PixelInput
{
	precise float4 pos : SV_Position;

#ifdef OBJECTSHADER_USE_CLIPPLANE
	float clip : SV_ClipDistance0;
#endif // OBJECTSHADER_USE_CLIPPLANE

#if defined(OBJECTSHADER_USE_INSTANCEINDEX) || defined(OBJECTSHADER_USE_DITHERING) || defined(OBJECTSHADER_USE_CAMERAINDEX)
	uint poi : INSTANCEPOINTER;
#endif // OBJECTSHADER_USE_INSTANCEINDEX || OBJECTSHADER_USE_DITHERING || OBJECTSHADER_USE_CAMERAINDEX

#if defined(PREPASS) && !defined(OBJECTSHADER_COMPILE_MS)
	uint primitiveID : PRIMITIVEID;
#endif // defined(PREPASS) && !defined(OBJECTSHADER_COMPILE_MS)

#ifdef OBJECTSHADER_USE_UVSETS
	float4 uvsets : UVSETS;
#endif // OBJECTSHADER_USE_UVSETS

#ifdef OBJECTSHADER_USE_TANGENT
	float4 tan : TANGENT;
#endif // OBJECTSHADER_USE_TANGENT

#ifdef OBJECTSHADER_USE_NORMAL
	float3 nor : NORMAL;
#endif // OBJECTSHADER_USE_NORMAL

#ifdef OBJECTSHADER_USE_COMMON
	half2 ao_wet : COMMON;
	float2 atl : ATLAS;
#endif // OBJECTSHADER_USE_COMMON

#ifdef OBJECTSHADER_USE_COLOR
	half4 color : COLOR;
#endif // OBJECTSHADER_USE_COLOR

#if !defined(OBJECTSHADER_COMPILE_PS) && !defined(OBJECTSHADER_COMPILE_MS)
#ifdef OBJECTSHADER_USE_RENDERTARGETARRAYINDEX
	uint RTIndex : SV_RenderTargetArrayIndex;
#endif // OBJECTSHADER_USE_RENDERTARGETARRAYINDEX
#ifdef OBJECTSHADER_USE_VIEWPORTARRAYINDEX
	uint VPIndex : SV_ViewportArrayIndex;
#endif // OBJECTSHADER_USE_VIEWPORTARRAYINDEX
#endif // !defined(OBJECTSHADER_COMPILE_PS) && !defined(OBJECTSHADER_COMPILE_MS)

#ifdef OBJECTSHADER_USE_INSTANCEINDEX
	inline uint GetInstanceIndex()
	{
		ShaderMeshInstancePointer pointer;
		pointer.data = poi;
		return pointer.GetInstanceIndex();
	}
#endif // OBJECTSHADER_USE_INSTANCEINDEX

#ifdef OBJECTSHADER_USE_DITHERING
	inline half GetDither()
	{
		ShaderMeshInstancePointer pointer;
		pointer.data = poi;
		return pointer.GetDither();
	}
#endif // OBJECTSHADER_USE_DITHERING

#ifdef OBJECTSHADER_USE_CAMERAINDEX
	inline uint GetCameraIndex()
	{
		ShaderMeshInstancePointer pointer;
		pointer.data = poi;
		return pointer.GetCameraIndex();
	}
#endif // OBJECTSHADER_USE_CAMERAINDEX
	
#ifdef OBJECTSHADER_USE_UVSETS
	inline float4 GetUVSets()
	{
		return uvsets;
	}
#endif // OBJECTSHADER_USE_UVSETS

	inline float3 GetPos3D()
	{
#ifdef OBJECTSHADER_USE_CAMERAINDEX
		ShaderCamera camera = GetCameraIndexed(GetCameraIndex());
#else
		ShaderCamera camera = GetCamera();
#endif // OBJECTSHADER_USE_CAMERAINDEX

		return camera.screen_to_world(pos);
	}

	inline float3 GetViewVector()
	{
#ifdef OBJECTSHADER_USE_CAMERAINDEX
		ShaderCamera camera = GetCameraIndexed(GetCameraIndex());
#else
		ShaderCamera camera = GetCamera();
#endif // OBJECTSHADER_USE_CAMERAINDEX

		return camera.screen_to_nearplane(pos) - GetPos3D(); // ortho support, cannot use cameraPos!
	}
};

PixelInput vertex_to_pixel_export(VertexInput input)
{
	VertexSurface surface;
	surface.create(GetMaterial(), input);

	PixelInput Out;
	
	Out.pos = surface.position;

#ifdef OBJECTSHADER_USE_CAMERAINDEX
	ShaderCamera camera = GetCameraIndexed(input.GetInstancePointer().GetCameraIndex());
#else
	ShaderCamera camera = GetCamera();
#endif // OBJECTSHADER_USE_CAMERAINDEX
	
#if defined(PREPASS) && defined(OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER)
	Out.primitiveID = input.GetPrimitiveID();
#endif // defined(PREPASS) && defined(OBJECTSHADER_USE_PROVOKING_INDEX_BUFFER)

#ifndef OBJECTSHADER_USE_NOCAMERA
	Out.pos = mul(camera.view_projection, Out.pos);
#endif // OBJECTSHADER_USE_NOCAMERA

#ifdef OBJECTSHADER_USE_CLIPPLANE
	Out.clip = dot(surface.position, camera.clip_plane);
#endif // OBJECTSHADER_USE_CLIPPLANE

#if defined(OBJECTSHADER_USE_INSTANCEINDEX) || defined(OBJECTSHADER_USE_DITHERING) || defined(OBJECTSHADER_USE_CAMERAINDEX)
	Out.poi = input.GetInstancePointer().data;
#endif // OBJECTSHADER_USE_INSTANCEINDEX || OBJECTSHADER_USE_DITHERING || OBJECTSHADER_USE_CAMERAINDEX

#ifdef OBJECTSHADER_USE_COLOR
	Out.color = surface.color;
#endif // OBJECTSHADER_USE_COLOR

#ifdef OBJECTSHADER_USE_UVSETS
	Out.uvsets = surface.uvsets;
#endif // OBJECTSHADER_USE_UVSETS

#ifdef OBJECTSHADER_USE_NORMAL
	Out.nor = surface.normal;
#endif // OBJECTSHADER_USE_NORMAL

#ifdef OBJECTSHADER_USE_COMMON
	Out.atl = surface.atlas;
	Out.ao_wet = half2(surface.ao, surface.wet);
#endif // OBJECTSHADER_USE_COMMON

#ifdef OBJECTSHADER_USE_TANGENT
	Out.tan = surface.tangent;
#endif // OBJECTSHADER_USE_TANGENT

#if !defined(OBJECTSHADER_COMPILE_PS) && !defined(OBJECTSHADER_COMPILE_MS)
#ifdef OBJECTSHADER_USE_RENDERTARGETARRAYINDEX
	Out.RTIndex = camera.output_index;
#endif // OBJECTSHADER_USE_RENDERTARGETARRAYINDEX
#ifdef OBJECTSHADER_USE_VIEWPORTARRAYINDEX
	Out.VPIndex = camera.output_index;
#endif // OBJECTSHADER_USE_VIEWPORTARRAYINDEX
#endif // !defined(OBJECTSHADER_COMPILE_PS) && !defined(OBJECTSHADER_COMPILE_MS)

	return Out;
}


// OBJECT SHADER PROTOTYPE
///////////////////////////

#ifdef OBJECTSHADER_COMPILE_VS

// Vertex shader base:
PixelInput main(VertexInput input)
{
	return vertex_to_pixel_export(input);
}

#endif // OBJECTSHADER_COMPILE_VS


#ifdef OBJECTSHADER_COMPILE_PS

// Possible switches:
//	PREPASS				-	assemble object shader for depth prepass rendering
//	DEPTHONLY			-	assemble object shader for depth prepass rendering with no return
//	TRANSPARENT			-	assemble object shader for tiled forward transparent rendering
//	ENVMAPRENDERING		-	modify object shader for envmap rendering
//	PLANARREFLECTION	-	include planar reflection sampling
//	PARALLAXOCCLUSIONMAPPING					-	include parallax occlusion mapping computation
//	WATER				-	include specialized water shader code
//  ... and other material type specific defines

#if defined(__PSSL__) && defined(PREPASS) && !defined(DEPTHONLY)
#pragma PSSL_target_output_format (target 0 FMT_32_R)
#endif // __PSSL__ && PREPASS

#ifdef DISABLE_ALPHATEST
#define APPEND_COVERAGE_OUTPUT
#else
#define APPEND_COVERAGE_OUTPUT , out uint coverage : SV_Coverage
#endif // DISABLE_ALPHATEST

#if defined(EARLY_DEPTH_STENCIL) || defined(GG_EARLY_NOWRITE)
// GGMAX 3.185: GG_EARLY_NOWRITE = the transparent shader for pipelines that do not write depth. write_mipmap_feedback below is a UAV
// write, and a shader with one is only depth-tested AFTER it ran unless this attribute is there: every hidden transparent pixel was lit in
// full. With no depth write the early test gives the same picture, alpha cutouts included.
[earlydepthstencil]
#endif // EARLY_DEPTH_STENCIL

// entry point:
#ifdef PREPASS
#ifdef DEPTHONLY
void main(PixelInput input APPEND_COVERAGE_OUTPUT)
#else
uint main(PixelInput input APPEND_COVERAGE_OUTPUT) : SV_Target
#endif // DEPTHONLY
#else
float4 main(PixelInput input, in bool is_frontface : SV_IsFrontFace APPEND_COVERAGE_OUTPUT) : SV_Target
#endif // PREPASS


// Pixel shader base:
{
#ifdef OBJECTSHADER_USE_CAMERAINDEX
	ShaderCamera camera = GetCameraIndexed(input.GetCameraIndex());
#else
	ShaderCamera camera = GetCamera();
#endif // OBJECTSHADER_USE_CAMERAINDEX

	const min16uint2 pixel = input.pos.xy; // no longer pixel center!
	const float2 ScreenCoord = input.pos.xy * camera.internal_resolution_rcp; // use pixel center!

	Surface surface;
	surface.init();
	surface.P = input.GetPos3D();
	surface.V = input.GetViewVector();
	float dist = length(surface.V);
	surface.V /= dist;
	
#ifdef OBJECTSHADER_USE_UVSETS
	float4 uvsets = input.GetUVSets();
#endif // OBJECTSHADER_USE_UVSETS

#ifdef GG_TERRAIN_TRIPLANAR
	// GGMAX 3.164: every derivative the side projections need, taken HERE in uniform control flow - the triplanar block
	// branches per pixel (steepness) and per layer, where implicit derivatives are undefined
	const float3 gg_tp_dPdx = ddx(surface.P);
	const float3 gg_tp_dPdy = ddy(surface.P);
	const float2 gg_tp_duvdx = ddx(uvsets.xy);
	const float2 gg_tp_duvdy = ddy(uvsets.xy);
	float gg_tp_s = 0;          // the steep weight this pixel ended with (debug view 28)
	float2 gg_tp_pw = 0;        // the X / Z plane weights
#endif // GG_TERRAIN_TRIPLANAR

#ifdef TILEDFORWARD
	// ★★★ GGMAX 3.35c: RESTORED. 3.34 removed this from the Super Quick rungs as a per-pixel
	// saving, and it cost more than it bought: this write is how the texture streamer learns which
	// mip levels a material needs. Without it a full-resolution texture never gets its high mips and
	// stays blurred, which made "Full" look worse than "Half" in the Texture Detail dropdown.
	//
	// ★ A performance mode may make things cheaper. It may not quietly overrule a setting the user
	// chose - and Texture Detail is precisely that setting.
	write_mipmap_feedback(push.materialIndex, ddx_coarse(uvsets), ddy_coarse(uvsets));
#endif // TILEDFORWARD

#ifdef OBJECTSHADER_USE_INSTANCEINDEX
	ShaderMeshInstance meshinstance = load_instance(input.GetInstanceIndex());
#endif // OBJECTSHADER_USE_INSTANCEINDEX

	ShaderMaterial material = GetMaterial();


#ifdef OBJECTSHADER_USE_NORMAL
#ifndef PREPASS
	// GGMAX BR-0067: the triangle's own normal towards the viewer (derivatives taken here, outside the branch)
	const float3 gg_geonormal = cross(ddx(surface.P), ddy(surface.P));
#endif // PREPASS
	if (is_frontface == false)
	{
		input.nor = -input.nor;
#ifndef PREPASS
		surface.gg_backface_geonormal = (half3)(normalize(gg_geonormal) * (dot(gg_geonormal, surface.V) < 0 ? -1.0 : 1.0));
#endif // PREPASS
	}
	surface.N = normalize(input.nor);
	surface.facenormal = surface.N;
#ifndef PREPASS
	if (GetFrame().options & OPTION_BIT_DEBUG_NORMAL_VIS)
	{
		return float4(surface.facenormal * 0.5 + 0.5, 1.0);
	}
#endif
#endif // OBJECTSHADER_USE_NORMAL

#ifdef OBJECTSHADER_USE_COMMON
	surface.occlusion = input.ao_wet.x;
#endif // OBJECTSHADER_USE_COMMON

#ifdef OBJECTSHADER_USE_TANGENT
	surface.T = input.tan;
	surface.T.w = surface.T.w < 0 ? -1 : 1;
	half3 bitangent = cross(surface.T.xyz, input.nor) * surface.T.w;
	float3x3 TBN = float3x3(surface.T.xyz, bitangent, input.nor); // unnormalized TBN! http://www.mikktspace.com/
	
	surface.T.xyz = normalize(surface.T.xyz);

#ifndef PREPASS
	// GGMAX 1.62: tangent-frame visualization (harness SET_TANGENTVIS) — per-frame stability
	// forensics for the skinned normal-map flicker. Early-out with raw data as color.
	[branch]
	switch (GG_DEBUGVIS)
	{
	case 1: return float4(surface.T.xyz * 0.5 + 0.5, 1);                       // world tangent
	case 2: return float4(normalize(input.nor) * 0.5 + 0.5, 1);                // vertex normal
	case 4: return surface.T.w < 0 ? float4(1, 0, 0, 1) : float4(0, 1, 0, 1);  // handedness
	case 16: return float4(frac(surface.P * 0.05), 1);                         // world-position grid (skinned vertex stability)
	default: break;
	}
#endif // PREPASS

#ifdef PARALLAXOCCLUSIONMAPPING
	[branch]
	if (material.textures[DISPLACEMENTMAP].IsValid())
	{
		Texture2D<half4> tex = bindless_textures_half4[descriptor_index(material.textures[DISPLACEMENTMAP].texture_descriptor)];
		float2 uv = material.textures[DISPLACEMENTMAP].GetUVSet() == 0 ? uvsets.xy : uvsets.zw;
		float2 uv_dx = ddx_coarse(uv);
		float2 uv_dy = ddy_coarse(uv);

		ParallaxOcclusionMapping_Impl(
			uvsets,
			surface.V,
			TBN,
			material.GetParallaxOcclusionMapping(),
			tex,
			uv,
			uv_dx,
			uv_dy
		);
	}
#endif // PARALLAXOCCLUSIONMAPPING

#endif // OBJECTSHADER_USE_TANGENT


#ifdef OBJECTSHADER_USE_UVSETS

#ifndef PREPASS
	// GGMAX 1.62b tangent-vis: FINAL UV of the basecolor lookup (post-parallax), animation live.
	// 6 = raw frac(uv) as RG. 7 = frac(uv*64) amplified grid — one 8-bit gray step = uv shift of
	// ~6e-5 (~1/8 texel at 2048), so even sub-texel per-frame UV drift shows as pattern crawl.
	[branch]
	switch (GG_DEBUGVIS)
	{
	case 6:
	{
		float2 gg_uv = material.textures[BASECOLORMAP].GetUVSet() == 0 ? uvsets.xy : uvsets.zw;
		return float4(frac(gg_uv), 0, 1);
	}
	case 7:
	{
		float2 gg_uv = material.textures[BASECOLORMAP].GetUVSet() == 0 ? uvsets.xy : uvsets.zw;
		return float4(frac(gg_uv * 64.0), 0, 1);
	}
	default: break;
	}
#endif // PREPASS

#if !defined(INTERIORMAPPING) && !defined(GG_SQ_FLAT)
	// GGMAX 3.34: GG_SQ_FLAT is the no-texture rung and skips this. Nothing downstream of it in
	// that rung reads a texture either, so the whole sampler path drops out of the shader.
	[branch]
#ifdef PREPASS
	if (material.textures[BASECOLORMAP].IsValid())
#else
	if (material.textures[BASECOLORMAP].IsValid() && (GetFrame().options & OPTION_BIT_DISABLE_ALBEDO_MAPS) == 0)
#endif // PREPASS
	{
		surface.baseColor *= material.textures[BASECOLORMAP].Sample(sampler_objectshader, uvsets);
	}
#endif // !INTERIORMAPPING && !GG_SQ_FLAT
	
#if defined(PREPASS) || defined(TRANSPARENT)
	[branch]
	if (material.textures[TRANSPARENCYMAP].IsValid())
	{
		surface.baseColor.a *= material.textures[TRANSPARENCYMAP].Sample(sampler_objectshader, uvsets).r;
	}
#endif // PREPASS || TRANSPARENT

#endif // OBJECTSHADER_USE_UVSETS


#ifdef OBJECTSHADER_USE_COLOR
	surface.baseColor *= input.color;
#endif // OBJECTSHADER_USE_COLOR

#if defined(GG_SQ_FLAT) || defined(GG_SQ_AMBIENT)
	// ★★★ GGMAX 3.34: Super Quick rungs 1 and 2 end here.
	//
	// GetAmbient is one SampleLevel of the global probe cube at its LAST mip - a 1x1 texel that
	// every wave in the frame hits, so it is cache-resident after the first pixel. The sun term is
	// two constant-buffer reads and a dot product. Together they cost a handful of ALU, and they
	// are what stops the scene being a silhouette: shapes still read, the sky still lights them
	// from the right side, and the material still has its own colour.
	//
	// ★ No fog on the FLAT rung deliberately. ApplyFog is cheap but not free, and FLAT exists to be
	// the floor - the one number that says how much of Opaque Scene is not pixel shading at all.
	{
		// The scale is not free-hand: it mirrors what the real path does to a directional light.
		// light_directional accumulates light_color * NdotL into direct.diffuse, ApplyLighting then
		// divides direct.diffuse by PI and multiplies by surface.albedo. Dropping the /PI here made
		// the first build render pure white - three times over-exposed, plus bloom on top.
		//
		// ★ The 0.45 is a real albedo. surface.baseColor on this rung is the material colour with no
		// texture, and GameGuru materials are overwhelmingly white - a perfect-white diffuse surface
		// under a real sun is snow, and the scene washes out with no shape left to look at. Real
		// surfaces sit around 0.2-0.5. This is the one number here that is a judgement rather than a
		// derivation, and it only affects how the diagnostic rung LOOKS, never what it costs.
		const half3 gg_ambient = GetAmbient(surface.N);
		const half gg_ndl = saturate(dot(surface.N, GetSunDirection()));
		half4 gg_color = surface.baseColor;
#ifdef GG_SQ_FLAT
		gg_color.rgb *= 0.45;
#endif // GG_SQ_FLAT
		gg_color.rgb *= gg_ambient + GetSunColor() * gg_ndl * (1.0 / PI);
#ifdef GG_SQ_AMBIENT
		ApplyFog(dist, surface.V, gg_color);
#endif // GG_SQ_AMBIENT
		return saturateMediump(gg_color);
	}
#endif // GG_SQ_FLAT || GG_SQ_AMBIENT

#ifndef PREPASS
	// GGMAX 1.62b tangent-vis: albedo-chain contributors
	[branch]
	switch (GG_DEBUGVIS)
	{
#ifdef OBJECTSHADER_USE_UVSETS
	case 8:  // raw basecolor texture sample
		if (material.textures[BASECOLORMAP].IsValid())
			return float4(material.textures[BASECOLORMAP].Sample(sampler_objectshader, uvsets).rgb, 1);
		return float4(1, 0, 1, 1); // magenta = no basecolor map
#endif
	case 9: return float4(surface.baseColor.rgb, 1);                            // final albedo input (x material & vertex color)
#ifdef OBJECTSHADER_USE_COLOR
	case 14: return float4(input.color.rgb, 1);                                 // vertex color
#endif
	default: break;
	}
#endif // PREPASS

#ifndef WATER
#if defined(OBJECTSHADER_USE_TANGENT) && !defined(GG_SUPERQUICK) // GGMAX 3.34: no normal mapping on the Super Quick rungs
	[branch]
	if (material.textures[NORMALMAP].IsValid())
	{
		surface.bumpColor = half3(material.textures[NORMALMAP].Sample(sampler_objectshader, uvsets).rg, 1);
		surface.bumpColor = surface.bumpColor * 2 - 1;
		// GGMAX 1.63: do NOT pre-scale rg by normal strength here — see the apply site below.
		// Pre-scaling pushes the normal near-parallel to the surface at strength>1, where
		// sub-texel sample drift under animation swings it wildly (the "boiling texture"
		// character shimmer, churn-proven 3x calmer at DX11 semantics).
	}
#endif // OBJECTSHADER_USE_TANGENT
#endif // WATER

	surface.layerMask = material.layerMask & meshinstance.layerMask;


	half4 surfaceMap = 1;
	// GGMAX 3.34: Super Quick leaves surfaceMap at 1. The IsUsingSpecularGlossinessWorkflow block
	// below then multiplies in the material's constant roughness / metalness / reflectance, so the
	// surface is still described correctly - just uniformly over the mesh instead of per texel.
#if defined(OBJECTSHADER_USE_UVSETS) && !defined(GG_SUPERQUICK)
	[branch]
	if (material.textures[SURFACEMAP].IsValid())
	{
		surfaceMap = material.textures[SURFACEMAP].Sample(sampler_objectshader, uvsets);
	}
#endif // OBJECTSHADER_USE_UVSETS && !GG_SUPERQUICK

#ifdef OBJECTSHADER_USE_EMISSIVE
	// Emissive map:
	// ★★★ GGMAX 3.35c: Super Quick emits NOTHING. This fixes a defect SHIPPED IN 3.34.
	//
	// 3.34 kept the emissive constant and dropped only the emissive MAP, with a comment reasoning
	// that the constant was free and that "a glowing material that went black would look broken".
	// That reasoning was exactly backwards. The constant is not the glow - the MAP is. GameGuru
	// content carries a white emissive constant and a mostly-black emissive map, so keeping one
	// without the other turned every surface in the level into a full-brightness emitter.
	//
	// ApplyLighting adds emissiveColor onto the final colour with nothing to bound it, so the frame
	// went to a white veil - over the sky and the water too, which is why it read as an exposure or
	// NaN fault rather than as a material fault.
	//
	// ★ Found with debugvis 15 (emissive), which showed the entire scene at 1.0. Two earlier
	// theories - metalness and then roughness - were both wrong, and both were arrived at by
	// READING the code. The channel views settled it in one screenshot.
	//
	// ⚠ The general rule this belongs to: when a fast path drops a TEXTURE, it must substitute a
	// sane value for everything that texture supplied - not leave the multiply's identity behind.
	// The identity of a multiply is the maximum of the range, which is the worst possible default.
	// Same class of mistake as surfaceMap = 1 below.
	surface.emissiveColor = 0;
#ifndef GG_SUPERQUICK
	surface.emissiveColor = material.GetEmissive();
#if defined(OBJECTSHADER_USE_UVSETS) && !defined(GG_SUPERQUICK)
	[branch]
	if (any(surface.emissiveColor) && material.textures[EMISSIVEMAP].IsValid())
	{
		half4 emissiveMap = material.textures[EMISSIVEMAP].Sample(sampler_objectshader, uvsets);
		surface.emissiveColor *= emissiveMap.rgb * emissiveMap.a;
	}
#endif // OBJECTSHADER_USE_UVSETS && !GG_SUPERQUICK

	surface.emissiveColor *= meshinstance.GetEmissive();
#endif // !GG_SUPERQUICK
#endif // OBJECTSHADER_USE_EMISSIVE

#ifndef PREPASS
	// GGMAX 1.62b tangent-vis: surface-map / emissive contributors
	[branch]
	switch (GG_DEBUGVIS)
	{
	case 10: return float4(surfaceMap.rgb, 1);                    // ORM texture sample (occ/rough/metal)
	case 15: return float4(surface.emissiveColor, 1);             // emissive
	default: break;
	}
#endif // PREPASS

#ifdef OBJECTSHADER_USE_UVSETS
#ifdef TERRAINBLENDED
	[branch]
	if (material.GetTerrainBlendRcp() > 0)
	{
		// Blend object into terrain material:
		ShaderTerrain terrain = GetScene().terrain;
		[branch]
		if(terrain.chunk_buffer >= 0)
		{
			int2 chunk_coord = floor((surface.P.xz - terrain.center_chunk_pos.xz) / terrain.chunk_size);
			if(chunk_coord.x >= -terrain.chunk_buffer_range && chunk_coord.x <= terrain.chunk_buffer_range && chunk_coord.y >= -terrain.chunk_buffer_range && chunk_coord.y <= terrain.chunk_buffer_range)
			{
				uint chunk_idx = flatten2D(chunk_coord + terrain.chunk_buffer_range, terrain.chunk_buffer_range * 2 + 1);
				ShaderTerrainChunk chunk = bindless_structured_terrain_chunks[descriptor_index(terrain.chunk_buffer)][chunk_idx];
				
				[branch]
				if(chunk.heightmap >= 0)
				{
					Texture2D terrain_heightmap = bindless_textures[NonUniformResourceIndex(descriptor_index(chunk.heightmap))];
					float2 chunk_min = terrain.center_chunk_pos.xz + chunk_coord * terrain.chunk_size;
					float2 chunk_max = terrain.center_chunk_pos.xz + terrain.chunk_size + chunk_coord * terrain.chunk_size;
					float2 terrain_uv = saturate(inverse_lerp(chunk_min, chunk_max, surface.P.xz));
					float terrain_height0 = terrain_heightmap.SampleLevel(sampler_linear_clamp, terrain_uv, 0).r;
					float terrain_height1 = terrain_heightmap.SampleLevel(sampler_linear_clamp, terrain_uv, 0, int2(1, 0)).r;
					float terrain_height2 = terrain_heightmap.SampleLevel(sampler_linear_clamp, terrain_uv, 0, int2(0, 1)).r;
					float3 P0 = float3(0, terrain_height0, 0); 
					float3 P1 = float3(1, terrain_height1, 0); 
					float3 P2 = float3(0, terrain_height2, 1);
					float3 terrain_normal = normalize(cross(P2 - P0, P1 - P0));
					float terrain_height = lerp(terrain.min_height, terrain.max_height, terrain_height0);
					float object_height = surface.P.y;
					float diff = (object_height - terrain_height) * material.GetTerrainBlendRcp();
					float blend = 1 - sqr(saturate(diff));
					//blend *= lerp(1, saturate((noise_gradient_3D(surface.P * 2) * 0.5 + 0.5) * 2), saturate(diff));
					//terrain_uv = lerp(saturate(inverse_lerp(chunk_min, chunk_max, surface.P.xz - surface.N.xz * diff)), terrain_uv, saturate(surface.N.y)); // uv stretching improvement: stretch in normal direction if normal gets horizontal
					ShaderMaterial terrain_material = load_material(chunk.materialID);
					terrain_uv = mad(terrain_uv, terrain_material.texMulAdd.xy, terrain_material.texMulAdd.zw);
					float4 terrain_baseColor = terrain_material.textures[BASECOLORMAP].Sample(sampler_objectshader, terrain_uv.xyxy);
					float4 terrain_bumpColor = terrain_material.textures[NORMALMAP].Sample(sampler_objectshader, terrain_uv.xyxy);
					float4 terrain_surfaceMap = terrain_material.textures[SURFACEMAP].Sample(sampler_objectshader, terrain_uv.xyxy);
					float3 terrain_emissiveMap = terrain_material.textures[EMISSIVEMAP].Sample(sampler_objectshader, terrain_uv.xyxy).rgb;
					surface.baseColor = lerp(surface.baseColor, terrain_baseColor, blend);
					surface.bumpColor = lerp(surface.bumpColor, terrain_bumpColor.rgb * 2 - 1, blend);
					surfaceMap = lerp(surfaceMap, terrain_surfaceMap, blend);
					surface.emissiveColor += terrain_emissiveMap * terrain_material.GetEmissive() * blend;
					input.nor = lerp(input.nor, terrain_normal, blend);
					TBN[2] = input.nor;
					surface.N = normalize(input.nor);
				}
			}
		}
	}
#endif // TERRAINBLENDED
#endif // OBJECTSHADER_USE_UVSETS

#if defined(GG_TERRAIN_TRIPLANAR) && defined(OBJECTSHADER_USE_UVSETS) && defined(OBJECTSHADER_USE_TANGENT) && defined(OBJECTSHADER_USE_NORMAL)
	// ★★★ GGMAX 3.164: TERRAIN TRIPLANAR ON STEEP SLOPES (Lee 2026-11-07). The virtual texture above is a top-down projection
	// (chunk UV = world x, z), so on a steep wall each VT texel is smeared down the whole wall: vertical streaks. Here, on
	// pixels steeper than the band, the chunk's own blendmap layers are sampled directly from the SIDE - the world (z, -y)
	// plane for walls facing +-x, (-x, -y) for walls facing +-z, weighted by |n.x|^4 / |n.z|^4 - and faded in over the VT
	// result: albedo, the surface map and the normal. Everything mirrors terrainVirtualTextureUpdateCS so the band does not
	// step: the same layer -> material table, the same splat average, GetBaseColor() * texture, float4(1, roughness,
	// metalness, reflectance) * surface map, a missing normal map = flat 0.5, the same world tiling (cap repeats per chunk,
	// gg_tile_uv_scale_lod at the VT's near rungs) and the VT's sRGB round trip. Data in the chunk material's userdata
	// (wiTerrain.cpp UpdateVirtualTexturesCPU): y = blendmap SRV + 1, z = layer table SRV + 1, w = packed parameters.
	// Resident (near-ring) chunks only: there uvsets.xy IS the chunk UV the blendmap is addressed by.
	[branch]
	if (material.userdata.y != 0 && material.userdata.z != 0 && material.textures[BASECOLORMAP].sparse_residencymap_descriptor >= 0)
	{
		const uint tp_w = material.userdata.w;
		const uint tp_layers = tp_w & 63u;
		const bool tp_normals = (tp_w & 64u) == 0;
		const float tp_cap = (float)((tp_w >> 8u) & 255u);
		const float tp_hold = (float)((tp_w >> 16u) & 15u);
		const float tp_start = (float)((tp_w >> 20u) & 63u) / 63.0;
		const float tp_end = max((float)((tp_w >> 26u) & 63u) / 63.0, tp_start + 0.01);
		const float3 tp_n = surface.N;   // the interpolated vertex normal (front-face flipped) - smooth across triangles
		float tp_s = smoothstep(tp_start, tp_end, 1 - abs(tp_n.y));
		// Fade out where the VT itself leaves the cap: its repeats per chunk are res * 2^hold / dim, capped - full at VT
		// lods where that stays >= cap for a 2048 texture, gone one lod later (beyond it the top-down tiling halves per
		// rung and the side planes would show a different scale in the band).
		{
			Texture2D<uint4> tp_rmap = bindless_textures_uint4[descriptor_index(material.textures[BASECOLORMAP].sparse_residencymap_descriptor)];
			float2 tp_vtc;
			tp_rmap.GetDimensions(tp_vtc.x, tp_vtc.y);
			const float2 tp_vdim = tp_vtc * SVT_TILE_SIZE;
			const float tp_vlod = get_lod(uint2(tp_vdim), gg_tp_duvdx, gg_tp_duvdy, material.textures[BASECOLORMAP].GetAnisotropy()) + SVT_MIP_BIAS;
			const float tp_lodfull = log2(max(tp_vdim.x, tp_vdim.y) * exp2(tp_hold) / (max(tp_cap, 1.0) * 2048.0));
			tp_s *= saturate(tp_lodfull + 1 - tp_vlod);
		}
		[branch]
		if (tp_s > 0.002 && tp_cap > 0 && GetScene().terrain.chunk_size > 0)   // review: chunk_size is 0 until the centre chunk exists
		{
			float2 tp_pw = pow(abs(tp_n.xz), 4.0);
			tp_pw /= max(tp_pw.x + tp_pw.y, 1e-6);
			if (tp_pw.x < 0.05) tp_pw = float2(0, 1);
			else if (tp_pw.y < 0.05) tp_pw = float2(1, 0);
			const float tp_sx = tp_n.x < 0 ? -1.0 : 1.0;
			const float tp_sz = tp_n.z < 0 ? -1.0 : 1.0;
			const float tp_k = tp_cap / GetScene().terrain.chunk_size;   // the VT's world tiling: cap repeats per chunk
			// u along the wall as a viewer facing it sees it (no mirror), v = -y (texture down = world down)
			const float2 tp_uvX = float2(surface.P.z * tp_sx, -surface.P.y) * tp_k;
			const float2 tp_uvZ = float2(-surface.P.x * tp_sz, -surface.P.y) * tp_k;
			const float2 tp_dXdx = float2(gg_tp_dPdx.z * tp_sx, -gg_tp_dPdx.y) * tp_k;
			const float2 tp_dXdy = float2(gg_tp_dPdy.z * tp_sx, -gg_tp_dPdy.y) * tp_k;
			const float2 tp_dZdx = float2(-gg_tp_dPdx.x * tp_sz, -gg_tp_dPdx.y) * tp_k;
			const float2 tp_dZdy = float2(-gg_tp_dPdy.x * tp_sz, -gg_tp_dPdy.y) * tp_k;

			Texture2DArray tp_blend = bindless_textures2DArray[descriptor_index(int(material.userdata.y) - 1)];
			ByteAddressBuffer tp_table = bindless_buffers[descriptor_index(int(material.userdata.z) - 1)];
			float4 tp_albedo = 0;
			float4 tp_surf = 0;
			float2 tp_nX = 0, tp_nZ = 0;
			float tp_wsum = 0;
			for (uint li = 0; li < tp_layers; ++li)
			{
				const float w = tp_blend.SampleLevel(sampler_linear_clamp, float3(uvsets.xy, (float)li), 0).r;
				[branch]
				if (w <= 0)
					continue;
				ShaderMaterial lm = load_material(tp_table.Load(li * 4u));

				float4 lbase = lm.GetBaseColor();
				[branch]
				if (lm.textures[BASECOLORMAP].IsValid())
				{
					Texture2D tex = bindless_textures[descriptor_index(lm.textures[BASECOLORMAP].texture_descriptor)];
					float4 c = 0;
					[branch] if (tp_pw.x > 0) c += tp_pw.x * tex.SampleGrad(sampler_objectshader, tp_uvX, tp_dXdx, tp_dXdy);
					[branch] if (tp_pw.y > 0) c += tp_pw.y * tex.SampleGrad(sampler_objectshader, tp_uvZ, tp_dZdx, tp_dZdy);
					lbase *= c;
				}
				tp_albedo += w * lbase;

				float4 lsurf = float4(1, lm.GetRoughness(), lm.GetMetalness(), lm.GetReflectance());
				[branch]
				if (lm.textures[SURFACEMAP].IsValid())
				{
					Texture2D tex = bindless_textures[descriptor_index(lm.textures[SURFACEMAP].texture_descriptor)];
					float4 c = 0;
					[branch] if (tp_pw.x > 0) c += tp_pw.x * tex.SampleGrad(sampler_objectshader, tp_uvX, tp_dXdx, tp_dXdy);
					[branch] if (tp_pw.y > 0) c += tp_pw.y * tex.SampleGrad(sampler_objectshader, tp_uvZ, tp_dZdx, tp_dZdy);
					lsurf *= c;
				}
				tp_surf += w * lsurf;

				[branch]
				if (tp_normals)
				{
					float2 nx = 0.5, nz = 0.5;   // a layer with no normal map is FLAT (the CS's splat rule)
					[branch]
					if (lm.textures[NORMALMAP].IsValid())
					{
						Texture2D tex = bindless_textures[descriptor_index(lm.textures[NORMALMAP].texture_descriptor)];
						[branch] if (tp_pw.x > 0) nx = tex.SampleGrad(sampler_objectshader, tp_uvX, tp_dXdx, tp_dXdy).rg;
						[branch] if (tp_pw.y > 0) nz = tex.SampleGrad(sampler_objectshader, tp_uvZ, tp_dZdx, tp_dZdy).rg;
					}
					tp_nX += w * nx;
					tp_nZ += w * nz;
				}
				tp_wsum += w;
			}
			[branch]
			if (tp_wsum > 0)
			{
				const float tp_rcp = 1.0 / tp_wsum;
				tp_albedo *= tp_rcp;
				tp_surf *= tp_rcp;
				// the VT keeps ApplySRGBCurve_Fast(c) in a BC1_SRGB view, read back through the exact curve: same round trip,
				// or the band shows a brightness step
				tp_albedo.rgb = RemoveSRGBCurve(ApplySRGBCurve_Fast(tp_albedo.rgb));
				// as stock: the VT sample times input.color (which already carries the chunk material's base colour)
				half4 tp_final = half4(tp_albedo);
#ifdef OBJECTSHADER_USE_COLOR
				tp_final *= input.color;
#endif // OBJECTSHADER_USE_COLOR
				surface.baseColor.rgb = lerp(surface.baseColor.rgb, tp_final.rgb, (half)tp_s);
				surfaceMap = lerp(surfaceMap, (half4)tp_surf, (half)tp_s);
				[branch]
				if (tp_normals)
				{
					// UDN per plane in that plane's own frame (T = d(world)/du, B = d(world)/dv: v = -y, DirectX green-down
					// maps as DX11 GameGuru's terrain read them), added to the surface normal, then mixed with the VT's
					// bumped normal by the steep weight and handed back to the stock apply below in the chunk's tangent
					// space through the EXACT inverse of the (unnormalised) TBN: the interpolated tangent and normal are only
					// orthogonal at the vertices, so a per-row projection would not round-trip (review 3.164).
					const float2 tnX = tp_nX * tp_rcp * 2 - 1;
					const float2 tnZ = tp_nZ * tp_rcp * 2 - 1;
					const float3 tp_B = float3(0, -1, 0);
					const float3 tp_NwX = tnX.x * float3(0, 0, tp_sx) + tnX.y * tp_B;
					const float3 tp_NwZ = tnZ.x * float3(-tp_sz, 0, 0) + tnZ.y * tp_B;
					const float3 tp_Nside = normalize(tp_n + tp_pw.x * tp_NwX + tp_pw.y * tp_NwZ);
					const float3 tp_T = TBN[0], tp_Bt = TBN[1], tp_Nt = TBN[2];
					const float3 tp_Nvt = any(surface.bumpColor) ? normalize(mul((float3)surface.bumpColor, TBN)) : tp_n;
					const float3 tp_Nf = normalize(lerp(tp_Nvt, tp_Nside, tp_s));
					// bump such that mul(bump, TBN) = bump.x*T + bump.y*B + bump.z*N = Nf: Cramer's rule with the cofactors
					const float3 tp_c0 = cross(tp_Bt, tp_Nt), tp_c1 = cross(tp_Nt, tp_T), tp_c2 = cross(tp_T, tp_Bt);
					const float tp_det = dot(tp_T, tp_c0);
					[flatten]
					if (abs(tp_det) > 1e-10)
						surface.bumpColor = half3(float3(dot(tp_Nf, tp_c0), dot(tp_Nf, tp_c1), dot(tp_Nf, tp_c2)) / tp_det);
					else
						surface.bumpColor = half3(
							dot(tp_Nf, tp_T) / max(dot(tp_T, tp_T), 1e-8),
							dot(tp_Nf, tp_Bt) / max(dot(tp_Bt, tp_Bt), 1e-8),
							dot(tp_Nf, tp_Nt) / max(dot(tp_Nt, tp_Nt), 1e-8));
				}
				gg_tp_s = tp_s;
				gg_tp_pw = tp_pw;
			}
		}
	}
#ifndef PREPASS
	[branch]
	if (GG_DEBUGVIS == 28)
		return float4(gg_tp_s, gg_tp_s * gg_tp_pw.x, gg_tp_s * gg_tp_pw.y, 1);   // GGMAX 3.164: r = steep weight, g/b = X/Z plane
#endif // PREPASS
#endif // GG_TERRAIN_TRIPLANAR

	[branch]
	if (!material.IsUsingSpecularGlossinessWorkflow())
	{
		// Premultiply these before evaluating decals:
		surfaceMap.g *= material.GetRoughness();
		surfaceMap.b *= material.GetMetalness();
		surfaceMap.a *= material.GetReflectance();
	}

#ifdef TILEDFORWARD
	const uint flat_tile_index = GetFlatTileIndex(pixel);
#endif // TILEDFORWARD

#ifndef PREPASS
#ifndef WATER
#ifdef FORWARD
	ForwardDecals(surface, surfaceMap, sampler_objectshader_clamp);
#endif // FORWARD

#if defined(TILEDFORWARD) && !defined(GG_SUPERQUICK)
	// GGMAX 3.34: decals walk the tile's decal list and sample the decal atlas per pixel.
	TiledDecals(surface, flat_tile_index, surfaceMap, sampler_objectshader_clamp);
#endif // TILEDFORWARD && !GG_SUPERQUICK
#endif // WATER
#endif // PREPASS


#ifndef WATER
#ifdef OBJECTSHADER_USE_TANGENT
	[branch]
	if (any(surface.bumpColor))
	{
		// GGMAX 1.63: DX11-parity normal strength. Old engine: N = normalize(lerp(N, bumped,
		// strength)) on the UNSCALED sample, then bumpColor *= strength for downstream users
		// (planar reflection UV shift, refraction) — the response saturates gracefully above 1.
		// New-engine rg pre-scale made strength 4 boil under animation. Water path (below)
		// already uses this exact lerp pattern.
		surface.N = normalize(lerp(surface.N, mul(surface.bumpColor, TBN), material.GetNormalMapStrength()));
		surface.bumpColor.rg *= material.GetNormalMapStrength();
	}
#ifndef PREPASS
	// GGMAX 1.62 tangent-vis (continued): post-bump modes
	[branch]
	switch (GG_DEBUGVIS)
	{
	case 3: return float4(surface.N * 0.5 + 0.5, 1);                                    // final bumped normal
	case 5: return float4(surface.bumpColor.rg * 0.5 + 0.5, 0, 1);                      // strength-scaled map sample
#ifdef OBJECTSHADER_USE_UVSETS
	case 21: // RAW normal-map texel data, no scale/expand (content-churn detector)
		if (material.textures[NORMALMAP].IsValid())
			return float4(material.textures[NORMALMAP].Sample(sampler_objectshader, uvsets).rg, 0, 1);
		return float4(1, 0, 1, 1);
	case 22: // RAW normal-map, forced mip 0 point-of-truth (kills aniso/mip footprint variation)
		if (material.textures[NORMALMAP].IsValid())
		{
			float2 gg_nuv = material.textures[NORMALMAP].GetUVSet() == 0 ? uvsets.xy : uvsets.zw;
			return float4(bindless_textures_half4[descriptor_index(material.textures[NORMALMAP].texture_descriptor)].SampleLevel(sampler_linear_wrap, gg_nuv, 0).rg, 0, 1);
		}
		return float4(1, 0, 1, 1);
#endif
	default: break;
	}
#endif // PREPASS
#endif // OBJECTSHADER_USE_TANGENT
#endif // WATER


	half4 specularMap = 1;

#if defined(OBJECTSHADER_USE_UVSETS) && !defined(GG_SUPERQUICK) // GGMAX 3.34
	[branch]
	if (material.textures[SPECULARMAP].IsValid())
	{
		specularMap = material.textures[SPECULARMAP].Sample(sampler_objectshader, uvsets);
	}
#endif // OBJECTSHADER_USE_UVSETS && !GG_SUPERQUICK


#ifdef GG_SUPERQUICK
	// ★★★ GGMAX 3.35f: substitute for the ORM texture instead of leaving the multiply identity.
	//
	// This fixes a defect SHIPPED IN 3.34, and it is the SECOND instance of the same mistake in one
	// change (the first was emissive, 3.35c above). The rungs skip the ORM fetch, which left
	// surfaceMap at 1 - and 1 is not a neutral value here, it is the MAXIMUM of every channel:
	//
	//     roughness   = surfaceMap.g -> the material constant, Wicked's default 0.2, glossy
	//     metalness   = surfaceMap.b -> the material constant
	//     reflectance = surfaceMap.a -> the material constant
	//     albedo      = baseColor * (1 - max(reflectance, metalness))
	//
	// GameGuru content leaves those constants at 1 and lets the ORM map supply the real per-texel
	// value, so max(reflectance, metalness) came out at 1 and ALBEDO WENT TO ZERO. Interiors, which
	// are lit almost entirely by indirect diffuse and so have nothing but albedo to show, rendered
	// BLACK. Outdoors it was less obvious because the content there happens to use lower constants.
	//
	// ★ Found with debugvis 23, added for this hunt: indirect diffuse was IDENTICAL between stock
	// and the rung, which left only albedo, F and occlusion, and no way to look at the first two.
	// Three theories reached by reading the code - metalness, then roughness, then lightmaps - were
	// all wrong. One channel view was right.
	//
	// The substituted values describe a plain matte dielectric: fully rough, no metal, no
	// reflectance, no occlusion darkening. f0 then falls out at 0, so there is no specular lobe and
	// no environment reflection to sample - which is both correct for "no shine detail" and the
	// cheapest thing the BRDF can do.
	//
	// ⚠ THE RULE, paid for twice tonight: when a fast path drops a texture, substitute a sane value
	// for everything that texture supplied. Never leave the multiply's identity behind - for a
	// modulation map the identity is the top of the range, which is the worst possible default.
	surfaceMap = half4(1, 1, 0, 0);
	specularMap = 1;
#endif // GG_SUPERQUICK

	surface.create(material, surface.baseColor, surfaceMap, specularMap);

	// GGMAX 3.35f: the roughness override that used to sit here is gone - surfaceMap.g = 1 above
	// does the same job in the one place that now owns every ORM substitution.
	
	

#ifdef OBJECTSHADER_USE_COMMON
	half wet = input.ao_wet.y;
	if(wet > 0)
	{
		surface.albedo = lerp(surface.albedo, 0, wet);
		surface.roughness = clamp(surface.roughness * sqr(1 - wet), 0.01, 1);
		surface.N = normalize(lerp(surface.N, input.nor, wet));
	}
#endif // OBJECTSHADER_USE_COMMON


#if defined(OBJECTSHADER_USE_UVSETS) && !defined(GG_SUPERQUICK) // GGMAX 3.34
	// Secondary occlusion map:
	[branch]
	if (material.IsOcclusionEnabled_Secondary() && material.textures[OCCLUSIONMAP].IsValid())
	{
		surface.occlusion *= material.textures[OCCLUSIONMAP].Sample(sampler_objectshader, uvsets).r;
	}
#endif // OBJECTSHADER_USE_UVSETS && !GG_SUPERQUICK


#if !defined(PREPASS) && !defined(ENVMAPRENDERING) && !defined(TRANSPARENT) && !defined(CARTOON) && !defined(GG_SUPERQUICK)
	// GGMAX 3.34: SSAO lookup. The MSAO pass itself still runs and still costs its own row in the
	// profiler - Super Quick only stops the object shader reading the result.
	[branch]
	if (camera.texture_ao_index >= 0)
	{
		surface.occlusion *= bindless_textures_half4[descriptor_index(camera.texture_ao_index)].SampleLevel(sampler_linear_clamp, ScreenCoord, 0).r;
	}
#endif // !PREPASS && !ENVMAPRENDERING && !TRANSPARENT && !CARTOON && !GG_SUPERQUICK

#ifndef PREPASS
	// GGMAX 1.62b tangent-vis: derived surface parameters (post surface.create)
	[branch]
	switch (GG_DEBUGVIS)
	{
	case 11: return float4(surface.roughness.xxx, 1);             // final roughness
	case 12: return float4(surface.f0, 1);                        // specular F0
	case 13: return float4(surface.occlusion.xxx, 1);             // occlusion (vertex AO x map x SSAO)
	default: break;
	}
#endif // PREPASS


#ifdef ANISOTROPIC
	surface.aniso.strength = material.GetAnisotropy();
	surface.aniso.direction = half2(material.GetAnisotropyCos(), material.GetAnisotropySin());

#ifdef OBJECTSHADER_USE_UVSETS
	[branch]
	if (material.textures[ANISOTROPYMAP].IsValid())
	{
		half2 anisotropyTexture = material.textures[ANISOTROPYMAP].Sample(sampler_objectshader, uvsets).rg * 2 - 1;
		surface.aniso.strength *= length(anisotropyTexture);
		surface.aniso.direction = mul(half2x2(surface.aniso.direction.x, surface.aniso.direction.y, -surface.aniso.direction.y, surface.aniso.direction.x), normalize(anisotropyTexture));
	}
#endif // OBJECTSHADER_USE_UVSETS

	surface.aniso.T = normalize(mul(TBN, half3(surface.aniso.direction, 0)));

#endif // ANISOTROPIC


#ifdef SHEEN
	surface.sheen.color = material.GetSheenColor();
	surface.sheen.roughness = material.GetSheenRoughness();

#ifdef OBJECTSHADER_USE_UVSETS
	[branch]
	if (material.textures[SHEENCOLORMAP].IsValid())
	{
		surface.sheen.color = material.textures[SHEENCOLORMAP].Sample(sampler_objectshader, uvsets).rgb;
	}
	[branch]
	if (material.textures[SHEENROUGHNESSMAP].IsValid())
	{
		surface.sheen.roughness = material.textures[SHEENROUGHNESSMAP].Sample(sampler_objectshader, uvsets).a;
	}
#endif // OBJECTSHADER_USE_UVSETS
#endif // SHEEN


#ifdef CLEARCOAT
	surface.clearcoat.factor = material.GetClearcoat();
	surface.clearcoat.roughness = material.GetClearcoatRoughness();
	surface.clearcoat.N = input.nor;

#ifdef OBJECTSHADER_USE_UVSETS
	[branch]
	if (material.textures[CLEARCOATMAP].IsValid())
	{
		surface.clearcoat.factor = material.textures[CLEARCOATMAP].Sample(sampler_objectshader, uvsets).r;
	}
	[branch]
	if (material.textures[CLEARCOATROUGHNESSMAP].IsValid())
	{
		surface.clearcoat.roughness = material.textures[CLEARCOATROUGHNESSMAP].Sample(sampler_objectshader, uvsets).g;
	}
#ifdef OBJECTSHADER_USE_TANGENT
	[branch]
	if (material.textures[CLEARCOATNORMALMAP].IsValid())
	{
		half3 clearcoatNormalMap = half3(material.textures[CLEARCOATNORMALMAP].Sample(sampler_objectshader, uvsets).rg, 1);
		clearcoatNormalMap = clearcoatNormalMap * 2 - 1;
		surface.clearcoat.N = mul(clearcoatNormalMap, TBN);
	}
#endif // OBJECTSHADER_USE_TANGENT

	surface.clearcoat.N = normalize(surface.clearcoat.N);

#endif // OBJECTSHADER_USE_UVSETS
#endif // CLEARCOAT

	surface.sss = material.GetSSS();
	surface.sss_inv = material.GetSSSInverse();

#ifdef WATER
	surface.extinction = material.GetSheenColor().rgb; // Note: sheen color is repurposed as extinction color for water
#endif // WATER

	surface.pixel = pixel;
	surface.screenUV = ScreenCoord;

	surface.update();

#ifndef PREPASS
	// ★ GGMAX 3.35e: the two DERIVED terms ApplyLighting multiplies everything by. Everything
	// else in this debug set is either an input to surface.create or an output of the light
	// loops; albedo and F sit between the two and were invisible. Added while chasing an
	// interior that went black on a Super Quick rung with an identical indirect-diffuse channel,
	// which narrowed the cause to exactly these two and left no way to look at either.
	[branch]
	switch (GG_DEBUGVIS)
	{
	case 23: return float4(surface.albedo, 1);   // baseColor * (1 - max(reflectance, metalness))
	case 24: return float4(surface.F, 1);        // EnvBRDFApprox - diffuse is scaled by (1 - F)
	default: break;
	}
#endif // PREPASS

	half3 ambient = GetAmbient(surface.N);
	ambient = lerp(ambient, ambient * surface.sss.rgb, saturate(surface.sss.a));

	Lighting lighting;
	lighting.create(0, 0, ambient, 0);

	
	half4 color = surface.baseColor;

#ifdef WATER
	//NORMALMAP
	half2 bumpColor0 = 0;
	half2 bumpColor1 = 0;
	half2 bumpColor2 = 0;
	[branch]
	if (material.textures[NORMALMAP].IsValid())
	{
		Texture2D<half4> texture_normalmap = bindless_textures_half4[descriptor_index(material.textures[NORMALMAP].texture_descriptor)];
		const float2 UV_normalMap = material.textures[NORMALMAP].GetUVSet() == 0 ? uvsets.xy : uvsets.zw;
		bumpColor0 = 2 * texture_normalmap.Sample(sampler_objectshader, UV_normalMap - material.texMulAdd.ww).rg - 1;
		bumpColor1 = 2 * texture_normalmap.Sample(sampler_objectshader, UV_normalMap + material.texMulAdd.zw).rg - 1;
	}
	[branch]
	if (camera.texture_waterriples_index >= 0)
	{
		bumpColor2 = bindless_textures_half4[descriptor_index(camera.texture_waterriples_index)].SampleLevel(sampler_linear_clamp, ScreenCoord, 0).rg;
	}
	surface.bumpColor = half3(bumpColor0 + bumpColor1 + bumpColor2, 1)  * material.GetRefraction();
	surface.N = normalize(lerp(surface.N, mul(normalize(surface.bumpColor), TBN), material.GetNormalMapStrength()));
	surface.bumpColor.rg *= material.GetNormalMapStrength();

	[branch]
	if (camera.texture_reflection_index >= 0)
	{
		//REFLECTION
		float4 reflectionUV = mul(camera.reflection_view_projection, float4(surface.P, 1));
		reflectionUV.xy /= reflectionUV.w;
		reflectionUV.xy = clipspace_to_uv(reflectionUV.xy) + surface.bumpColor.rg;
		half3 reflectiveColor = bindless_textures_half4[descriptor_index(camera.texture_reflection_index)].SampleLevel(sampler_linear_mirror, reflectionUV.xy, 0).rgb;
		[branch]
		if(camera.texture_reflection_depth_index >= 0)
		{
			// GGMAX 3.90: twin of the oceanSurfacePS.hlsl change - point -> linear on a depth that
			// drives a hard blend. This #ifdef WATER block is DEAD in GG (no SHADERTYPE_WATER),
			// but it is a family member and diverging twins are how this codebase grows bugs.
			float reflectiveDepth = bindless_textures[descriptor_index(camera.texture_reflection_depth_index)].SampleLevel(sampler_linear_clamp, reflectionUV.xy, 0).r;
			float3 reflectivePosition = reconstruct_position(reflectionUV.xy, reflectiveDepth, camera.reflection_inverse_view_projection);
			float4 water_plane = camera.reflection_plane;
			float water_depth = -dot(float4(reflectivePosition, 1), water_plane);
			reflectiveColor.rgb = lerp(color.rgb, reflectiveColor.rgb, saturate(exp(-water_depth * color.a)));
		}
		lighting.indirect.specular += reflectiveColor * surface.F;
	}
#endif // WATER



#ifdef TRANSPARENT
	surface.transmission = lerp(material.GetTransmission(), 1, material.GetCloak());
	
	[branch]
	if (surface.transmission > 0)
	{
#ifdef OBJECTSHADER_USE_UVSETS
		[branch]
		if (material.textures[TRANSMISSIONMAP].IsValid())
		{
			half transmissionMap = (half)material.textures[TRANSMISSIONMAP].Sample(sampler_objectshader, uvsets).r;
			surface.transmission *= transmissionMap;
		}
#endif // OBJECTSHADER_USE_UVSETS

		[branch]
		if (camera.texture_refraction_index >= 0)
		{
			Texture2D<half4> texture_refraction = bindless_textures_half4[descriptor_index(camera.texture_refraction_index)];
			float2 size;
			float mipLevels;
			texture_refraction.GetDimensions(0, size.x, size.y, mipLevels);
			const float2 normal2D = mul((float3x3)camera.view, surface.N.xyz).xy;
			float2 perturbatedRefrTexCoords = ScreenCoord.xy + normal2D * lerp(material.GetRefraction(), 0.1, material.GetCloak());
			float mip = lerp(surface.roughness, 0.1, material.GetCloak()) * mipLevels;
			float chromatic = material.GetChromaticAberration() / size;
			half refractiveColorR = texture_refraction.SampleLevel(sampler_linear_clamp, perturbatedRefrTexCoords + float2(1, 1) * chromatic, mip).r;
			half refractiveColorG = texture_refraction.SampleLevel(sampler_linear_clamp, perturbatedRefrTexCoords + float2(0, 0) * chromatic, mip).g;
			half refractiveColorB = texture_refraction.SampleLevel(sampler_linear_clamp, perturbatedRefrTexCoords - float2(1, 1) * chromatic, mip).b;
			half3 refractiveColor = half3(refractiveColorR, refractiveColorG, refractiveColorB);
			surface.refraction.rgb = lerp(surface.albedo, 1, material.GetCloak()) * refractiveColor.rgb;
			surface.refraction.a = surface.transmission;
		}
	}
#endif // TRANSPARENT


#if defined(OBJECTSHADER_USE_COMMON) && !defined(GG_SUPERQUICK) // GGMAX 3.34
	LightMapping(meshinstance.lightmap, input.atl, lighting, surface);
#endif // OBJECTSHADER_USE_COMMON && !GG_SUPERQUICK


#ifdef PLANARREFLECTION
	lighting.indirect.specular += PlanarReflection(surface, surface.bumpColor.rg) * surface.F;
#endif


#ifdef FORWARD
	ForwardLighting(surface, lighting);
#endif // FORWARD


#ifdef TILEDFORWARD
	TiledLighting(surface, lighting, flat_tile_index);
#endif // TILEDFORWARD


#if !defined(WATER) && !defined(ENVMAPRENDERING) && !defined(TRANSPARENT) && !defined(CARTOON) && !defined(GG_SUPERQUICK) && !defined(GG_LEAN_OBJECT)
	// GGMAX 3.34: screen-space reflections and screen-space GI lookups.
	[branch]
	if (camera.texture_ssr_index >= 0)
	{
		half4 ssr = bindless_textures_half4[descriptor_index(camera.texture_ssr_index)].SampleLevel(sampler_linear_clamp, ScreenCoord, 0);
		lighting.indirect.specular = lerp(lighting.indirect.specular, ssr.rgb * surface.F, ssr.a);
	}
	[branch]
	if (camera.texture_ssgi_index >= 0)
	{
		surface.ssgi = bindless_textures_half4[descriptor_index(camera.texture_ssgi_index)].SampleLevel(sampler_linear_clamp, ScreenCoord, 0).rgb;
	}
#endif // !WATER && !ENVMAPRENDERING && !TRANSPARENT && !CARTOON && !GG_SUPERQUICK

#ifdef WATER
	[branch]
	if (camera.texture_refraction_index >= 0)
	{
		// Water refraction:
		float4 water_plane = camera.reflection_plane;
		const float camera_above_water = dot(float4(camera.position, 1), water_plane) < 0; 
		Texture2D<half4> texture_refraction = bindless_textures_half4[descriptor_index(camera.texture_refraction_index)];
		// First sample using full perturbation:
		float2 refraction_uv = ScreenCoord.xy + surface.bumpColor.rg;
		float refraction_depth = find_max_depth(refraction_uv, 2, 2);
		float3 refraction_position = reconstruct_position(refraction_uv, refraction_depth);
		float water_depth = -dot(float4(refraction_position, 1), water_plane);
		if(camera_above_water)
			water_depth = -water_depth;
		if(water_depth <= 0)
		{
			// Above water, fill holes by taking unperturbed sample:
			refraction_uv = ScreenCoord.xy;
		}
		else
		{
			// Below water, compute perturbation according to first sample water depth:
			refraction_uv = ScreenCoord.xy + surface.bumpColor.rg * saturate(1 - exp(-water_depth));
		}
		surface.refraction.rgb = (half3)texture_refraction.SampleLevel(sampler_linear_mirror, refraction_uv, 0).rgb;
		// Recompute depth params again with actual perturbation:
		refraction_depth = texture_depth.SampleLevel(sampler_point_clamp, refraction_uv, 0);
		refraction_position = reconstruct_position(refraction_uv, refraction_depth);
		water_depth = max(water_depth, -dot(float4(refraction_position, 1), water_plane));
		if(camera_above_water)
			water_depth = -water_depth;
		// Water fog computation:
		float waterfog = saturate(exp(-water_depth * color.a));
		float3 transmittance = saturate(exp(-water_depth * surface.extinction * color.a));
		surface.refraction.a = waterfog;
		surface.refraction.rgb *= transmittance;
		color.a = 1;
	}
#endif // WATER

#ifndef PREPASS
	// GGMAX 1.62b tangent-vis: lighting channels (Reinhard x/(1+x) so HDR stays readable)
	[branch]
	switch (GG_DEBUGVIS)
	{
	case 17: { float3 c = lighting.direct.diffuse;    return float4(c / (1 + c), 1); }  // sun/local diffuse incl shadows
	case 18: { float3 c = lighting.direct.specular;   return float4(c / (1 + c), 1); }  // direct specular
	case 19: { float3 c = lighting.indirect.diffuse;  return float4(c / (1 + c), 1); }  // ambient/GI diffuse
	case 20: { float3 c = lighting.indirect.specular; return float4(c / (1 + c), 1); }  // reflections/probes
	// GGMAX 3.113: the three SUMMANDS of ApplyLighting's final colour, unencoded (linear HDR, the same
	// post-process as a normal frame). The Reinhard views above saturate on a bright sun - 17 read
	// "baked 0.94 of live" for a term that differed by more - so these compare like with like.
	// GGTerrainBakePS.hlsl answers the same three, which is what they were added for.
	case 25: return float4(surface.albedo * lighting.direct.diffuse / PI, 1);                                               // sun/local diffuse share
	case 26: return float4(surface.albedo * lighting.indirect.diffuse * GetGIBoost() * (1 - surface.F) * surface.occlusion, 1); // ambient diffuse share
	case 27: return float4(lighting.direct.specular + lighting.indirect.specular * surface.occlusion, 1);                    // specular share
	default: break;
	}
#endif // PREPASS

	ApplyLighting(surface, lighting, color);


#if defined(OBJECTSHADER_USE_INSTANCEINDEX) && !defined(GG_SUPERQUICK) // GGMAX 3.34: pow() per pixel
	half4 rimHighlight = meshinstance.GetRimHighlight();
	color.rgb += rimHighlight.rgb * pow(1 - surface.NdotV, rimHighlight.w);
#endif // OBJECTSHADER_USE_INSTANCEINDEX && !GG_SUPERQUICK


#ifdef UNLIT
	color = surface.baseColor;
#endif // UNLIT

#ifdef INTERIORMAPPING
	surface.baseColor.rgb += surface.emissiveColor;
	color = surface.baseColor * InteriorMapping(surface.P, surface.N, surface.V, material, meshinstance);
#endif // INTERIORMAPPING


// Transparent objects has been rendered separately from opaque, so let's apply it now.
// Must also be applied before fog since fog is layered over.
#ifdef TRANSPARENT
	ApplyAerialPerspective(ScreenCoord, surface.P, color);
#endif // TRANSPARENT


	ApplyFog(dist, surface.V, color);

#ifndef GG_SUPERQUICK
	color.rgb = mul(saturationMatrix(material.GetSaturation()), color.rgb); // GGMAX 3.34: 3x3 mul per pixel
#endif // !GG_SUPERQUICK

	color = saturateMediump(color);

	half alphatest = material.GetAlphaTest() + meshinstance.GetAlphaTest();

	half dithering = 0;
#ifndef DISABLE_ALPHATEST
#ifndef TRANSPARENT
#ifndef ENVMAPRENDERING
#ifdef OBJECTSHADER_USE_DITHERING
	dithering = input.GetDither();
#endif // OBJECTSHADER_USE_DITHERING
#endif // DISABLE_ALPHATEST
#endif // TRANSPARENT
#endif // ENVMAPRENDERING

#ifndef DISABLE_ALPHATEST
	coverage = AlphaToCoverage(color.a, alphatest, dithering, input.pos); // opaque soft alpha test (MSAA, temporal AA support)
#endif // DISABLE_ALPHATEST
	
	// end point:
#ifdef PREPASS
#ifndef DEPTHONLY
	PrimitiveID prim;
	prim.init();
	prim.primitiveIndex = input.primitiveID - GetMesh().indexOffset / 3;
	prim.instanceIndex = input.GetInstanceIndex();
	prim.subsetIndex = push.geometryIndex - meshinstance.geometryOffset;
	return prim.pack();
#endif // DEPTHONLY
#else
	return color;
#endif // PREPASS
}


#endif // OBJECTSHADER_COMPILE_PS



#endif // WI_OBJECTSHADER_HF

