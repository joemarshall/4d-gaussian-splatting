/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */
#include <iostream>
#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs_dc, const float* shs_ac, int8_t *clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* sh_dc = (glm::vec3*)shs_dc + idx;
	glm::vec3* sh_ac = ((glm::vec3*)shs_ac) + idx * max_coeffs;
	glm::vec3 result = SH_C0 * sh_dc[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh_ac[0] + SH_C1 * z * sh_ac[1] - SH_C1 * x * sh_ac[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh_ac[3] +
				SH_C2[1] * yz * sh_ac[4] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh_ac[5] +
				SH_C2[3] * xz * sh_ac[6] +
				SH_C2[4] * (xx - yy) * sh_ac[7];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh_ac[8] +
					SH_C3[1] * xy * z * sh_ac[9] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh_ac[10] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh_ac[11] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh_ac[12] +
					SH_C3[5] * z * (xx - yy) * sh_ac[13] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh_ac[14];
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

__device__ glm::vec3 computeColorFromSH_4D(int idx, int deg, int deg_t, int max_coeffs, const glm::vec3* means,
		 glm::vec3 campos, const float* shs_dc, const float* shs_ac, int8_t *clamped, const float* ts, const float *timestamp, const float time_duration)
{
	// The implementation is loosely based on code for
	// "Differentiable Point-Based Radiance Fields for
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	const float dir_t = ts[idx]-*timestamp;

	glm::vec3* sh_dc = (glm::vec3*)shs_dc + idx;
	glm::vec3* sh_ac = ((glm::vec3*)shs_ac) + idx * max_coeffs;

	float l0m0=SH_C0;
	glm::vec3 result = l0m0 * sh_dc[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;

		float l1m1 = -1 * SH_C1 * y;
		float l1m0 = SH_C1 * z;
		float l1p1 = -1 * SH_C1 * x;

		result += 
			l1m1 * sh_ac[0] +
			l1m0 * sh_ac[1] +
			l1p1 * sh_ac[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float l2m2 = SH_C2[0] * xy;
            float l2m1 = SH_C2[1] * yz;
            float l2m0 = SH_C2[2] * (2.0 * zz - xx - yy);
            float l2p1 = SH_C2[3] * xz;
            float l2p2 = SH_C2[4] * (xx - yy);

			result +=
                l2m2 * sh_ac[3] +
                l2m1 * sh_ac[4] +
                l2m0 * sh_ac[5] +
                l2p1 * sh_ac[6] +
                l2p2 * sh_ac[7];

			if (deg > 2)
			{
				float l3m3 = SH_C3[0] * y * (3 * xx - yy);
                float l3m2 = SH_C3[1] * xy * z;
                float l3m1 = SH_C3[2] * y * (4 * zz - xx - yy);
                float l3m0 = SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy);
                float l3p1 = SH_C3[4] * x * (4 * zz - xx - yy);
                float l3p2 = SH_C3[5] * z * (xx - yy);
                float l3p3 = SH_C3[6] * x * (xx - 3 * yy);

				result +=
					l3m3 * sh_ac[8] +
					l3m2 * sh_ac[9] +
					l3m1 * sh_ac[10] +
					l3m0 * sh_ac[11] +
					l3p1 * sh_ac[12] +
					l3p2 * sh_ac[13] +
					l3p3 * sh_ac[14];

				if (deg_t > 0){
					float t1 = cos(2 * MY_PI * dir_t / time_duration);

					result += t1 * (l0m0 * sh_ac[15] +
						l1m1 * sh_ac[16] +
						l1m0 * sh_ac[17] +
						l1p1 * sh_ac[18] + 
						l2m2 * sh_ac[19] +
						l2m1 * sh_ac[20] +
						l2m0 * sh_ac[21] +
						l2p1 * sh_ac[22] +
						l2p2 * sh_ac[23] + 
						l3m3 * sh_ac[24] +
						l3m2 * sh_ac[25] +
						l3m1 * sh_ac[26] +
						l3m0 * sh_ac[27] +
						l3p1 * sh_ac[28] +
						l3p2 * sh_ac[29] +
						l3p3 * sh_ac[30]);

					if (deg_t > 1){
						float t2 = cos(2 * MY_PI * dir_t * 2 / time_duration);

						result += t2 * (l0m0 * sh_ac[31] +
							l1m1 * sh_ac[32] +
							l1m0 * sh_ac[33] +
							l1p1 * sh_ac[34] + 
							l2m2 * sh_ac[35] +
							l2m1 * sh_ac[36] +
							l2m0 * sh_ac[37] +
							l2p1 * sh_ac[38] +
							l2p2 * sh_ac[39] + 
							l3m3 * sh_ac[40] +
							l3m2 * sh_ac[41] +
							l3m1 * sh_ac[42] +
							l3m0 * sh_ac[43] +
							l3p1 * sh_ac[44] +
							l3p2 * sh_ac[45] +
							l3p3 * sh_ac[46]);
					}

				}
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	// JM: added clamping at 5.0 as well as 0.0
	// to avoid overflow of sh coefficients
	// clamped[3 * idx + 0] = false;
	// clamped[3 * idx + 1] = false;
	// clamped[3 * idx + 2] = false;
	clamped[3 * idx + 0] = (result.x < 0? -1 : 0);
	clamped[3 * idx + 1] = (result.y < 0? -1 : 0);
	clamped[3 * idx + 2] = (result.z < 0? -1 : 0);
	return glm::max(result, 0.0f);
	// clamped[3 * idx + 0] = (result.x < 0? -1 : (result.x > 5.0 ? 1 : 0));
	// clamped[3 * idx + 1] = (result.y < 0? -1 : (result.y > 5.0 ? 1 : 0));
	// clamped[3 * idx + 2] = (result.z < 0? -1 : (result.z > 5.0 ? 1 : 0));
	// return glm::max(glm::min(result,5.0f), 0.0f);
}

__device__ float2 flowToPixels(
	const float2 &basePixelPos,
    const float3& p,
	const float inv_dt,
    const float* __restrict__ projmatrix,
    int W, int H)
{
    float4 p_hom = transformPoint4x4(p, projmatrix);
    float inv_w = 1.0f / (p_hom.w + 1e-7f);
    float u_ndc = p_hom.x * inv_w;
    float v_ndc = p_hom.y * inv_w;

    float2 pix;
    pix.x = ndc2Pix(u_ndc, W) ;
    pix.y = ndc2Pix(v_ndc, H) ;
	pix.x -= basePixelPos.x;
	pix.y -= basePixelPos.y;
	pix.x*= inv_dt;
	pix.y*= inv_dt;
    return pix;
}

// Perform initial steps for each Gaussian prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int D_t, int M,
	const float* orig_points,
	float* out_means3D,
	float* out_2d_flows,
	const float* ts,
	const glm::vec3* scales,
	const float* scales_t,
	const float scale_modifier,
	const glm::vec4* rotations,
	const glm::vec4* rotations_r,
	const float* opacities,
	const float* shs_dc,
	const float* shs_ac,
	int8_t *clamped,
	const float* cov3D_precomp,
	const float prefilter_var,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const float *timestamp,
	const float time_duration,
	const bool rot_4d, const int gaussian_dim, const bool force_sh_3d,
	const int W, int H,
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	float opacity = opacities[idx];
	// very low opacity, don't even project
	if(opacity<0.01)return;


	// Transform point by projecting
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float3 centreVelocity(0.0f, 0.0f, 0.0f);

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters.
	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else if (rot_4d) // gaussian_dim == 4 && rot_4d
	{
		bool time_mask=true;
		computeCov3D_conditional(scales[idx], scales_t[idx], scale_modifier,
			rotations[idx], rotations_r[idx], cov3Ds + idx * 6, p_orig, ts[idx], timestamp, idx, time_mask, opacity,
			prefilter_var,centreVelocity);
		if (!time_mask) return;
		cov3D = cov3Ds + idx * 6;
		out_means3D[idx*3+0]=p_orig.x;
		out_means3D[idx*3+1]=p_orig.y;
		out_means3D[idx*3+2]=p_orig.z;

	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
		if (gaussian_dim == 4){  // no rot_4d
            float dt = ts[idx]-*timestamp;
            float sigma = scales_t[idx] * scale_modifier;
		    float marginal_t = __expf(-0.5*dt*dt/((prefilter_var > 0.0) ? (prefilter_var + sigma) : sigma));
		    if (marginal_t <= 0.05) return;
		    opacity *= marginal_t;
		}
	}

	// very low opacity after time filtering, don't even project
	if(opacity<0.01)return;

	// Perform near culling, quit if outside.
	float3 p_view;
	if (!in_frustum(p_orig, viewmatrix, projmatrix, prefiltered, p_view))
		return;



	// Transform point by projecting
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };


	// Compute 2D screen-space covariance matrix
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix);

	// Invert covariance (EWA algorithm)
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles. 
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	float4 con_o = { conic.x, conic.y, conic.z, opacity };

	const float mult = 0.5f;

	const float flow_scale = 0.01f;
	const float inv_flow_scale = 100.0f;

	float3 offset_centre = { p_orig.x + centreVelocity.x*flow_scale, p_orig.y + centreVelocity.y*flow_scale, p_orig.z + centreVelocity.z*flow_scale };

	float2 velocity_2d = flowToPixels(point_image,offset_centre,inv_flow_scale, projmatrix, W, H);
	// centre velocity is in 0--1 space vs ndc in -1 -- 1 space so multiply by 2
	out_2d_flows[idx*2+0]=velocity_2d.x*2.0f;
	out_2d_flows[idx*2+1]=velocity_2d.y*2.0f;

	#if FASTGS_CULLING
		uint32_t tiles_count = duplicateToTilesTouched(point_image, con_o, grid, mult, 0, 0, 0, nullptr, nullptr);
		if (tiles_count == 0)
			return;
	#else

		uint2 rect_min, rect_max;
		getRect(point_image, my_radius, rect_min, rect_max, grid);
		if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0 || ((int)my_radius <= 0.4))
			return;
		uint32_t tiles_count = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
	
	#endif

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		glm::vec3 result;
		if (gaussian_dim == 3 || force_sh_3d){
			result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs_dc,shs_ac, clamped);
		}else{
			result = computeColorFromSH_4D(idx, D, D_t, M, (glm::vec3*)orig_points, *cam_pos, shs_dc,shs_ac, clamped, ts, timestamp, time_duration);
		}
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;
	// Inverse 2D covariance and opacity neatly pack into one float4
	conic_opacity[idx] = { conic.x, conic.y, conic.z, opacity };
	tiles_touched[idx] = tiles_count;
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float* __restrict__ flows,
	const int* __restrict__ metric_map,
	const float* __restrict__ depths,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_flow,
	float* __restrict__ out_depth,
	int* __restrict__ out_metric_count
)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };
	// flow uses sum of weights - (and zero otherwise) - so we don't lose flow due to alpha
	float Flow[2] = { 0 };
	float FlowWeight = {0};
	float D = { 0 };


	
	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;

			for (int ch = 0; ch < 2; ch++){
				Flow[ch] += flows[collected_id[j] * 2 + ch] * alpha * T;
			}
			FlowWeight += alpha * T;
			D += depths[collected_id[j]] * alpha * T;

			T = test_T;
			if(metric_map!=nullptr && out_metric_count!=nullptr){
				if(metric_map[pix_id] == 1)
				{
					atomicAdd(&(out_metric_count[collected_id[j]]), 1);
				}
			}


			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
		for (int ch = 0; ch < 2; ch++){
			out_flow[ch * H * W + pix_id] = T==1.0 ? 0 : Flow[ch] / (1.0-T);
		}
		out_depth[pix_id] = D;
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float* colors,
	float* out_2d_flows,
	const int* metric_map,
	const float* depths,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	float* out_color,
	float* out_flow,
	float* out_depth,
	int* out_metric_count
)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		means2D,
		colors,
		out_2d_flows,
		metric_map,
		depths,
		conic_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		out_flow,
		out_depth,
		out_metric_count);
}

void FORWARD::preprocess(int P, int D, int D_t, int M,
	const float* means3D,
	float* out_means3D,
	float* out_2d_flows,
	const float* ts,
	const glm::vec3* scales,
	const float* scales_t,
	const float scale_modifier,
	const glm::vec4* rotations,
	const glm::vec4* rotations_r,
	const float* opacities,
	const float* shs_dc,
	const float* shs_ac,
	int8_t *clamped,
	const float* cov3D_precomp,
	const float prefilter_var,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const float *timestamp,
	const float time_duration,
	const bool rot_4d, const int gaussian_dim, const bool force_sh_3d,
	const int W, int H,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	int* radii,
	float2* means2D,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, D_t, M,
		means3D,
		out_means3D,
		out_2d_flows,
		ts,
		scales,
		scales_t,
		scale_modifier,
		rotations,
		rotations_r,
		opacities,
		shs_dc,
		shs_ac,
		clamped,
		cov3D_precomp,
		prefilter_var,
		colors_precomp,
		viewmatrix,
		projmatrix,
		cam_pos,
		timestamp,
		time_duration,
		rot_4d, gaussian_dim, force_sh_3d,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		radii,
		means2D,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered
		);
}