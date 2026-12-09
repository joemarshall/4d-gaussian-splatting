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

#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;
#include <stdio.h>
// Backward pass for conversion of spherical harmonics to RGB for
// each Gaussian.
__device__ void computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs_dc, const float* shs_ac, const int8_t *clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans, glm::vec3* dL_dshs_dc,glm::vec3* dL_dshs_ac)
{
	// Compute intermediate values, as it is done during forward
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	glm::vec3* sh_dc = ((glm::vec3*)shs_dc) + idx;
	glm::vec3* sh_ac = ((glm::vec3*)shs_ac) + idx * max_coeffs;

	// Use PyTorch rule for clamping: if clamping was applied,
	// gradient becomes 0.
	// JM: actually, allow positive gradients if clamped at zero and negative if clamped at 1
	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x = (clamped[3 * idx + 0]==-1) ? 0 : (clamped[3 * idx + 0]==1) ? glm::min(0.0f, dL_dRGB.x) : dL_dRGB.x;
	dL_dRGB.y = (clamped[3 * idx + 1]==-1) ? 0 : (clamped[3 * idx + 1]==1) ? glm::min(0.0f, dL_dRGB.y) : dL_dRGB.y;
	dL_dRGB.z = (clamped[3 * idx + 2]==-1) ? 0 : (clamped[3 * idx + 2]==1) ? glm::min(0.0f, dL_dRGB.z) : dL_dRGB.z;
	// dL_dRGB.x = (clamped[3 * idx + 0]==-1) ? glm::max(0.0f, dL_dRGB.x) : (clamped[3 * idx + 0]==1) ? glm::min(0.0f, dL_dRGB.x) : dL_dRGB.x;
	// dL_dRGB.y = (clamped[3 * idx + 1]==-1) ? glm::max(0.0f, dL_dRGB.y) : (clamped[3 * idx + 1]==1) ? glm::min(0.0f, dL_dRGB.y) : dL_dRGB.y;
	// dL_dRGB.z = (clamped[3 * idx + 2]==-1) ? glm::max(0.0f, dL_dRGB.z) : (clamped[3 * idx + 2]==1) ? glm::min(0.0f, dL_dRGB.z) : dL_dRGB.z;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	// Target location for this Gaussian to write SH gradients to
	glm::vec3* d_dc = dL_dshs_dc + idx;
	glm::vec3* d_ac = dL_dshs_ac + idx * max_coeffs;

	// No tricks here, just high school-level calculus.
	float dRGBdsh0 = SH_C0;
	d_dc[0] = dRGBdsh0 * dL_dRGB;
	if (deg > 0)
	{
		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
		d_ac[0] = dRGBdsh1 * dL_dRGB;
		d_ac[1] = dRGBdsh2 * dL_dRGB;
		d_ac[2] = dRGBdsh3 * dL_dRGB;

		dRGBdx = -SH_C1 * sh_ac[2];
		dRGBdy = -SH_C1 * sh_ac[0];
		dRGBdz = SH_C1 * sh_ac[1];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
			d_ac[3] = dRGBdsh4 * dL_dRGB;
			d_ac[4] = dRGBdsh5 * dL_dRGB;
			d_ac[5] = dRGBdsh6 * dL_dRGB;
			d_ac[6] = dRGBdsh7 * dL_dRGB;
			d_ac[7] = dRGBdsh8 * dL_dRGB;

			dRGBdx += SH_C2[0] * y * sh_ac[3] + SH_C2[2] * 2.f * -x * sh_ac[5] + SH_C2[3] * z * sh_ac[6] + SH_C2[4] * 2.f * x * sh_ac[7];
			dRGBdy += SH_C2[0] * x * sh_ac[3] + SH_C2[1] * z * sh_ac[4] + SH_C2[2] * 2.f * -y * sh_ac[5] + SH_C2[4] * 2.f * -y * sh_ac[7];
			dRGBdz += SH_C2[1] * y * sh_ac[4] + SH_C2[2] * 2.f * 2.f * z * sh_ac[5] + SH_C2[3] * x * sh_ac[6];

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
				d_ac[8] = dRGBdsh9 * dL_dRGB;
				d_ac[9] = dRGBdsh10 * dL_dRGB;
				d_ac[10] = dRGBdsh11 * dL_dRGB;
				d_ac[11] = dRGBdsh12 * dL_dRGB;
				d_ac[12] = dRGBdsh13 * dL_dRGB;
				d_ac[13] = dRGBdsh14 * dL_dRGB;
				d_ac[14] = dRGBdsh15 * dL_dRGB;

				dRGBdx += (
					SH_C3[0] * sh_ac[8] * 3.f * 2.f * xy +
					SH_C3[1] * sh_ac[9] * yz +
					SH_C3[2] * sh_ac[10] * -2.f * xy +
					SH_C3[3] * sh_ac[11] * -3.f * 2.f * xz +
					SH_C3[4] * sh_ac[12] * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * sh_ac[13] * 2.f * xz +
					SH_C3[6] * sh_ac[14] * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * sh_ac[8] * 3.f * (xx - yy) +
					SH_C3[1] * sh_ac[9] * xz +
					SH_C3[2] * sh_ac[10] * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * sh_ac[11] * -3.f * 2.f * yz +
					SH_C3[4] * sh_ac[12] * -2.f * xy +
					SH_C3[5] * sh_ac[13] * -2.f * yz +
					SH_C3[6] * sh_ac[14] * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * sh_ac[9] * xy +
					SH_C3[2] * sh_ac[10] * 4.f * 2.f * yz +
					SH_C3[3] * sh_ac[11] * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * sh_ac[12] * 4.f * 2.f * xz +
					SH_C3[5] * sh_ac[13] * (xx - yy));
			}
		}
	}

	// The view direction is an input to the computation. View direction
	// is influenced by the Gaussian's mean, so SHs gradients
	// must propagate back into 3D position.
	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));

	// Account for normalization of direction
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the view-dependent color.
	// Additional mean gradient is accumulated in below methods.
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}


// Backward pass for conversion of spherical harmonics to RGB for
// each Gaussian.
__device__ void computeColorFromSH_4D(int idx, int deg, int deg_t, int max_coeffs, const glm::vec3* means, glm::vec3 campos,
            const float* shs_dc, const float* shs_ac, const int8_t *clamped, const float* ts, const float *timestamp, const float time_duration,
            const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans, glm::vec3* dL_dshs_dc, glm::vec3* dL_dshs_ac, float* dL_dts)
{
	// Compute intermediate values, as it is done during forward
	const float dir_t = ts[idx] - *timestamp;
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	glm::vec3* sh_dc = ((glm::vec3*)shs_dc) + idx;

	glm::vec3* sh_ac = ((glm::vec3*)shs_ac) + idx * max_coeffs;

	// Use PyTorch rule for clamping: if clamping was applied,
	// gradient becomes 0.
	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	glm::vec3 dRGBdt(0, 0, 0);

	// Target location for this Gaussian to write SH gradients to
	dL_dshs_dc = dL_dshs_dc + idx ;
	dL_dshs_ac = dL_dshs_ac + idx * max_coeffs;

	// No tricks here, just high school-level calculus.
	float l0m0 = SH_C0;

	float dRGBdsh0 = l0m0;
	dL_dshs_dc[0] = dRGBdsh0 * dL_dRGB;

	if (deg > 0){
	    float x = dir.x;
        float y = dir.y;
        float z = dir.z;

        float l1m1 = -1 * SH_C1 * y;
		float l1m0 = SH_C1 * z;
		float l1p1 = -1 * SH_C1 * x;

		float dl1m1_dy = -1 * SH_C1;
		float dl1m0_dz = SH_C1;
		float dl1p1_dx = -1 * SH_C1;

		dL_dshs_ac[0] = l0m0 * dL_dRGB;
		dL_dshs_ac[1] = l1m0 * dL_dRGB;
		dL_dshs_ac[2] = l1p1 * dL_dRGB;

		dRGBdx = dl1p1_dx * sh_ac[2];
		dRGBdy = dl1m1_dy * sh_ac[0];
		dRGBdz = dl1m0_dz * sh_ac[1];

		if (deg > 1){
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float l2m2 = SH_C2[0] * xy;
            float l2m1 = SH_C2[1] * yz;
            float l2m0 = SH_C2[2] * (2.0 * zz - xx - yy);
            float l2p1 = SH_C2[3] * xz;
            float l2p2 = SH_C2[4] * (xx - yy);

            float dl2m2_dx = SH_C2[0] * y;
            float dl2m2_dy = SH_C2[0] * x;
            float dl2m1_dy = SH_C2[1] * z;
            float dl2m1_dz = SH_C2[1] * y;
            float dl2m0_dx = -2 * SH_C2[2] * x;
            float dl2m0_dy = -2 * SH_C2[2] * y;
            float dl2m0_dz = 4 * SH_C2[2] * z;
            float dl2p1_dx = SH_C2[3] * z;
            float dl2p1_dz = SH_C2[3] * x;
            float dl2p2_dx = 2 * SH_C2[4] * x;
            float dl2p2_dy = -2 * SH_C2[4] * y;

			dL_dshs_ac[3] = l2m2 * dL_dRGB;
			dL_dshs_ac[4] = l2m1 * dL_dRGB;
			dL_dshs_ac[5] = l2m0 * dL_dRGB;
			dL_dshs_ac[6] = l2p1 * dL_dRGB;
			dL_dshs_ac[7] = l2p2 * dL_dRGB;

			dRGBdx += (
				dl2m2_dx * sh_ac[3] + dl2m0_dx * sh_ac[5] + dl2p1_dx * sh_ac[6] + dl2p2_dx * sh_ac[7]
			);
			dRGBdy += (
				dl2m2_dy * sh_ac[3] + dl2m1_dy * sh_ac[4] + dl2m0_dy * sh_ac[5] + dl2p2_dy * sh_ac[7]
			);
			dRGBdz += (
				dl2m1_dz * sh_ac[4] + dl2m0_dz * sh_ac[5] + dl2p1_dz * sh_ac[6]
			);

			if (deg > 2){
				float l3m3 = SH_C3[0] * y * (3 * xx - yy);
                float l3m2 = SH_C3[1] * xy * z;
                float l3m1 = SH_C3[2] * y * (4 * zz - xx - yy);
                float l3m0 = SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy);
                float l3p1 = SH_C3[4] * x * (4 * zz - xx - yy);
                float l3p2 = SH_C3[5] * z * (xx - yy);
                float l3p3 = SH_C3[6] * x * (xx - 3 * yy);

                float dl3m3_dx = SH_C3[0] * y * 6 * x;
                float dl3m3_dy = SH_C3[0] * (3 * xx - 3 * yy);
                float dl3m2_dx = SH_C3[1] * yz;
                float dl3m2_dy = SH_C3[1] * xz;
                float dl3m2_dz = SH_C3[1] * xy;
                float dl3m1_dx = -SH_C3[2] * y * 2 * x;
                float dl3m1_dy = SH_C3[2] * (4 * zz - xx - 3 * yy);
                float dl3m1_dz = SH_C3[2] * y * 8 * z;
                float dl3m0_dx = -SH_C3[3] * z * 6 * x;
                float dl3m0_dy = -SH_C3[3] * z * 6 * y;
                float dl3m0_dz = SH_C3[3] * (6 * zz - 3 * xx - 3 * yy);
                float dl3p1_dx = SH_C3[4] * (4 * zz - 3 * xx - yy);
                float dl3p1_dy = -SH_C3[4] * x * 2 * y;
                float dl3p1_dz = SH_C3[4] * x * 8 * z;
                float dl3p2_dx = SH_C3[5] * z * 2 * x;
                float dl3p2_dy = -SH_C3[5] * z * 2 * y;
                float dl3p2_dz = SH_C3[5] * (xx - yy);
                float dl3p3_dx = SH_C3[6] * (3 * xx - 3 * yy);
                float dl3p3_dy = -SH_C3[6] * x * 6 * y;

				dL_dshs_ac[8] = l3m3 * dL_dRGB;
				dL_dshs_ac[9] = l3m2 * dL_dRGB;
				dL_dshs_ac[10] = l3m1 * dL_dRGB;
				dL_dshs_ac[11] = l3m0 * dL_dRGB;
				dL_dshs_ac[12] = l3p1 * dL_dRGB;
				dL_dshs_ac[13] = l3p2 * dL_dRGB;
				dL_dshs_ac[14] = l3p3 * dL_dRGB;

				dRGBdx += (
					dl3m3_dx * sh_ac[8] +
					dl3m2_dx * sh_ac[9] +
					dl3m1_dx * sh_ac[10] +
					dl3m0_dx * sh_ac[11] +
					dl3p1_dx * sh_ac[12] +
					dl3p2_dx * sh_ac[13] +
					dl3p3_dx * sh_ac[14]
                );

				dRGBdy += (
                    dl3m3_dy * sh_ac[8] +
					dl3m2_dy * sh_ac[9] +
					dl3m1_dy * sh_ac[10] +
					dl3m0_dy * sh_ac[11] +
					dl3p1_dy * sh_ac[12] +
					dl3p2_dy * sh_ac[13] +
					dl3p3_dy * sh_ac[14]
                );

				dRGBdz += (
					dl3m2_dz * sh_ac[9] +
					dl3m1_dz * sh_ac[10] +
					dl3m0_dz * sh_ac[11] +
					dl3p1_dz * sh_ac[12] +
					dl3p2_dz * sh_ac[13]
                );

				if (deg_t > 0){
					float t1 = cos(2 * MY_PI * dir_t / time_duration);
					float dt1_dt = sin(2 * MY_PI * dir_t / time_duration) * 2 * MY_PI / time_duration;

					dL_dshs_ac[15] = t1 * l0m0 * dL_dRGB;
					dL_dshs_ac[16] = t1 * l1m1 * dL_dRGB;
					dL_dshs_ac[17] = t1 * l1m0 * dL_dRGB;
					dL_dshs_ac[18] = t1 * l1p1 * dL_dRGB;
					dL_dshs_ac[19] = t1 * l2m2 * dL_dRGB;
					dL_dshs_ac[20] = t1 * l2m1 * dL_dRGB;
					dL_dshs_ac[21] = t1 * l2m0 * dL_dRGB;
					dL_dshs_ac[22] = t1 * l2p1 * dL_dRGB;
					dL_dshs_ac[23] = t1 * l2p2 * dL_dRGB;
					dL_dshs_ac[24] = t1 * l3m3 * dL_dRGB;
					dL_dshs_ac[25] = t1 * l3m2 * dL_dRGB;
					dL_dshs_ac[26] = t1 * l3m1 * dL_dRGB;
					dL_dshs_ac[27] = t1 * l3m0 * dL_dRGB;
					dL_dshs_ac[28] = t1 * l3p1 * dL_dRGB;
					dL_dshs_ac[29] = t1 * l3p2 * dL_dRGB;
					dL_dshs_ac[30] = t1 * l3p3 * dL_dRGB;

					dRGBdt = dt1_dt * (
						l0m0 * sh_ac[15] +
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

					dRGBdx += t1 * (
						dl1p1_dx * sh_ac[18] + 
						dl2m2_dx * sh_ac[19] + 
						dl2m0_dx * sh_ac[21] + 
						dl2p1_dx * sh_ac[22] + 
						dl2p2_dx * sh_ac[23] + 
						dl3m3_dx * sh_ac[24] +
						dl3m2_dx * sh_ac[25] +
						dl3m1_dx * sh_ac[26] +
						dl3m0_dx * sh_ac[27] +
						dl3p1_dx * sh_ac[28] +
						dl3p2_dx * sh_ac[29] +
						dl3p3_dx * sh_ac[30]
					);

					dRGBdy += t1 * (
						dl1m1_dy * sh_ac[16] +
						dl2m2_dy * sh_ac[19] + 
						dl2m1_dy * sh_ac[20] + 
						dl2m0_dy * sh_ac[21] + 
						dl2p2_dy * sh_ac[23] + 
						dl3m3_dy * sh_ac[24] +
						dl3m2_dy * sh_ac[25] +
						dl3m1_dy * sh_ac[26] +
						dl3m0_dy * sh_ac[27] +
						dl3p1_dy * sh_ac[28] +
						dl3p2_dy * sh_ac[29] +
						dl3p3_dy * sh_ac[30]
					);

					dRGBdz += t1 * (
						dl1m0_dz * sh_ac[17] +
						dl2m1_dz * sh_ac[20] + 
						dl2m0_dz * sh_ac[21] + 
						dl2p1_dz * sh_ac[22] +
						dl3m2_dz * sh_ac[25] +
						dl3m1_dz * sh_ac[26] +
						dl3m0_dz * sh_ac[27] +
						dl3p1_dz * sh_ac[28] +
						dl3p2_dz * sh_ac[29]
					);

					if (deg_t > 1){
						float t2 = cos(2 * MY_PI * dir_t * 2 / time_duration);
						float dt2_dt = sin(2 * MY_PI * dir_t * 2 / time_duration) * 2 * MY_PI * 2 / time_duration;

						dL_dshs_ac[31] = t2 * l0m0 * dL_dRGB;
						dL_dshs_ac[32] = t2 * l1m1 * dL_dRGB;
						dL_dshs_ac[33] = t2 * l1m0 * dL_dRGB;
						dL_dshs_ac[34] = t2 * l1p1 * dL_dRGB;
						dL_dshs_ac[35] = t2 * l2m2 * dL_dRGB;
						dL_dshs_ac[36] = t2 * l2m1 * dL_dRGB;
						dL_dshs_ac[37] = t2 * l2m0 * dL_dRGB;
						dL_dshs_ac[38] = t2 * l2p1 * dL_dRGB;
						dL_dshs_ac[39] = t2 * l2p2 * dL_dRGB;
						dL_dshs_ac[40] = t2 * l3m3 * dL_dRGB;
						dL_dshs_ac[41] = t2 * l3m2 * dL_dRGB;
						dL_dshs_ac[42] = t2 * l3m1 * dL_dRGB;
						dL_dshs_ac[43] = t2 * l3m0 * dL_dRGB;
						dL_dshs_ac[44] = t2 * l3p1 * dL_dRGB;
						dL_dshs_ac[45] = t2 * l3p2 * dL_dRGB;
						dL_dshs_ac[46] = t2 * l3p3 * dL_dRGB;

						dRGBdt = dt2_dt * (
							l0m0 * sh_ac[31] +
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

						dRGBdx += t2 * (
							dl1p1_dx * sh_ac[34] + 
							dl2m2_dx * sh_ac[35] + 
							dl2m0_dx * sh_ac[37] + 
							dl2p1_dx * sh_ac[38] + 
							dl2p2_dx * sh_ac[39] + 
							dl3m3_dx * sh_ac[40] +
							dl3m2_dx * sh_ac[41] +
							dl3m1_dx * sh_ac[42] +
							dl3m0_dx * sh_ac[43] +
							dl3p1_dx * sh_ac[44] +
							dl3p2_dx * sh_ac[45] +
							dl3p3_dx * sh_ac[46]
						);

						dRGBdy += t2 * (
							dl1m1_dy * sh_ac[32] +
							dl2m2_dy * sh_ac[35] + 
							dl2m1_dy * sh_ac[36] + 
							dl2m0_dy * sh_ac[37] + 
							dl2p2_dy * sh_ac[39] + 
							dl3m3_dy * sh_ac[40] +
							dl3m2_dy * sh_ac[41] +
							dl3m1_dy * sh_ac[42] +
							dl3m0_dy * sh_ac[43] +
							dl3p1_dy * sh_ac[44] +
							dl3p2_dy * sh_ac[45] +
							dl3p3_dy * sh_ac[46]
						);

						dRGBdz += t2 * (
							dl1m0_dz * sh_ac[33] +
							dl2m1_dz * sh_ac[36] + 
							dl2m0_dz * sh_ac[37] + 
							dl2p1_dz * sh_ac[38] +
							dl3m2_dz * sh_ac[41] +
							dl3m1_dz * sh_ac[42] +
							dl3m0_dz * sh_ac[43] +
							dl3p1_dz * sh_ac[44] +
							dl3p2_dz * sh_ac[45]
						);
					}
				}
			}
		}
	}

	// The view direction is an input to the computation. View direction
	// is influenced by the Gaussian's mean, so SHs gradients
	// must propagate back into 3D position.
	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));

	// Account for normalization of direction
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });

	// Gradients of loss w.r.t. Gaussian means, but only the portion
	// that is caused because the mean affects the view-dependent color.
	// Additional mean gradient is accumulated in below methods.
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
	dL_dts[idx] += glm::dot(dRGBdt, dL_dRGB);
}

// Backward version of INVERSE 2D covariance matrix computation
// (due to length launched as separate kernel before other 
// backward steps contained in preprocess)
__global__ void computeCov2DCUDA(int P,
	const float3* means,
	const int* radii,
	const float* cov3Ds,
	const float h_x, float h_y,
	const float tan_fovx, float tan_fovy,
	const float* view_matrix,
	const float* dL_dconics,
	const float3* dL_dmean2D,
	float3* dL_dmeans,
	float* dL_dcov)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	// Reading location of 3D covariance for this Gaussian
	const float* cov3D = cov3Ds + 6 * idx;

	// Fetch gradients, recompute 2D covariance and relevant 
	// intermediate forward results needed in the backward.
	float3 mean = means[idx];
	float3 dL_dconic = { dL_dconics[4 * idx], dL_dconics[4 * idx + 1], dL_dconics[4 * idx + 3] };
	float3 t = transformPoint4x3(mean, view_matrix);
	
	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;
	
	const float x_grad_mul = txtz < -limx || txtz > limx ? 0 : 1;
	const float y_grad_mul = tytz < -limy || tytz > limy ? 0 : 1;

	glm::mat3 J = glm::mat3(h_x / t.z, 0.0f, -(h_x * t.x) / (t.z * t.z),
		0.0f, h_y / t.z, -(h_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		view_matrix[0], view_matrix[4], view_matrix[8],
		view_matrix[1], view_matrix[5], view_matrix[9],
		view_matrix[2], view_matrix[6], view_matrix[10]);

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 T = W * J;

	glm::mat3 cov2D = glm::transpose(T) * glm::transpose(Vrk) * T;

	// Use helper variables for 2D covariance entries. More compact.
	float a = cov2D[0][0] += 0.3f;
	float b = cov2D[0][1];
	float c = cov2D[1][1] += 0.3f;

	float denom = a * c - b * b;
	float dL_da = 0, dL_db = 0, dL_dc = 0;
	float denom2inv = 1.0f / ((denom * denom) + 0.0000001f);

	if (denom2inv != 0)
	{
		// Gradients of loss w.r.t. entries of 2D covariance matrix,
		// given gradients of loss w.r.t. conic matrix (inverse covariance matrix).
		// e.g., dL / da = dL / d_conic_a * d_conic_a / d_a
		dL_da = denom2inv * (-c * c * dL_dconic.x + 2 * b * c * dL_dconic.y + (denom - a * c) * dL_dconic.z);
		dL_dc = denom2inv * (-a * a * dL_dconic.z + 2 * a * b * dL_dconic.y + (denom - a * c) * dL_dconic.x);
		dL_db = denom2inv * 2 * (b * c * dL_dconic.x - (denom + 2 * b * b) * dL_dconic.y + a * b * dL_dconic.z);

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (diagonal).
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 0] = (T[0][0] * T[0][0] * dL_da + T[0][0] * T[1][0] * dL_db + T[1][0] * T[1][0] * dL_dc);
		dL_dcov[6 * idx + 3] = (T[0][1] * T[0][1] * dL_da + T[0][1] * T[1][1] * dL_db + T[1][1] * T[1][1] * dL_dc);
		dL_dcov[6 * idx + 5] = (T[0][2] * T[0][2] * dL_da + T[0][2] * T[1][2] * dL_db + T[1][2] * T[1][2] * dL_dc);

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (off-diagonal).
		// Off-diagonal elements appear twice --> double the gradient.
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 1] = 2 * T[0][0] * T[0][1] * dL_da + (T[0][0] * T[1][1] + T[0][1] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][1] * dL_dc;
		dL_dcov[6 * idx + 2] = 2 * T[0][0] * T[0][2] * dL_da + (T[0][0] * T[1][2] + T[0][2] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][2] * dL_dc;
		dL_dcov[6 * idx + 4] = 2 * T[0][2] * T[0][1] * dL_da + (T[0][1] * T[1][2] + T[0][2] * T[1][1]) * dL_db + 2 * T[1][1] * T[1][2] * dL_dc;
	}
	else
	{
		for (int i = 0; i < 6; i++)
			dL_dcov[6 * idx + i] = 0;
	}

	// Gradients of loss w.r.t. upper 2x3 portion of intermediate matrix T
	// cov2D = transpose(T) * transpose(Vrk) * T;
	float dL_dT00 = 2 * (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_da +
		(T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_db;
	float dL_dT01 = 2 * (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_da +
		(T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_db;
	float dL_dT02 = 2 * (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_da +
		(T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_db;
	float dL_dT10 = 2 * (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_dc +
		(T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_db;
	float dL_dT11 = 2 * (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_dc +
		(T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_db;
	float dL_dT12 = 2 * (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_dc +
		(T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_db;

	// Gradients of loss w.r.t. upper 3x2 non-zero entries of Jacobian matrix
	// T = W * J
	float dL_dJ00 = W[0][0] * dL_dT00 + W[0][1] * dL_dT01 + W[0][2] * dL_dT02;
	float dL_dJ02 = W[2][0] * dL_dT00 + W[2][1] * dL_dT01 + W[2][2] * dL_dT02;
	float dL_dJ11 = W[1][0] * dL_dT10 + W[1][1] * dL_dT11 + W[1][2] * dL_dT12;
	float dL_dJ12 = W[2][0] * dL_dT10 + W[2][1] * dL_dT11 + W[2][2] * dL_dT12;

	float tz = 1.f / t.z;
	float tz2 = tz * tz;
	float tz3 = tz2 * tz;

	// Gradients of loss w.r.t. transformed Gaussian mean t
	float dL_dtx = x_grad_mul * -h_x * tz2 * dL_dJ02;
	float dL_dty = y_grad_mul * -h_y * tz2 * dL_dJ12;
	float dL_dtz = -h_x * tz2 * dL_dJ00 - h_y * tz2 * dL_dJ11 + (2 * h_x * t.x) * tz3 * dL_dJ02 + (2 * h_y * t.y) * tz3 * dL_dJ12;

	// Account for transformation of mean to t
	// t = transformPoint4x3(mean, view_matrix);
	float3 dL_dmean = transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz+dL_dmean2D[idx].z }, view_matrix);

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the covariance matrix.
	// Additional mean gradient is accumulated in BACKWARD::preprocess.
	dL_dmeans[idx] = dL_dmean;
}

// Backward pass for the conversion of scale and rotation to a 
// 3D covariance matrix for each Gaussian. 
__device__ void computeCov3D(int idx, const glm::vec3 scale, float mod, const glm::vec4 rot, const float* dL_dcov3Ds, glm::vec3* dL_dscales, glm::vec4* dL_drots)
{
	// Recompute (intermediate) results for the 3D covariance computation.
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 S = glm::mat3(1.0f);

	glm::vec3 s = mod * scale;
	S[0][0] = s.x;
	S[1][1] = s.y;
	S[2][2] = s.z;

	glm::mat3 M = S * R;

	const float* dL_dcov3D = dL_dcov3Ds + 6 * idx;

	// glm::vec3 dunc(dL_dcov3D[0], dL_dcov3D[3], dL_dcov3D[5]);
	// glm::vec3 ounc = 0.5f * glm::vec3(dL_dcov3D[1], dL_dcov3D[2], dL_dcov3D[4]);

	// Convert per-element covariance loss gradients to matrix form
	glm::mat3 dL_dSigma = glm::mat3(
		dL_dcov3D[0], 0.5f * dL_dcov3D[1], 0.5f * dL_dcov3D[2],
		0.5f * dL_dcov3D[1], dL_dcov3D[3], 0.5f * dL_dcov3D[4],
		0.5f * dL_dcov3D[2], 0.5f * dL_dcov3D[4], dL_dcov3D[5]
	);

	// Compute loss gradient w.r.t. matrix M
	// dSigma_dM = 2 * M
	glm::mat3 dL_dM = 2.0f * M * dL_dSigma;

	glm::mat3 Rt = glm::transpose(R);
	glm::mat3 dL_dMt = glm::transpose(dL_dM);

	// Gradients of loss w.r.t. scale
	glm::vec3* dL_dscale = dL_dscales + idx;
	dL_dscale->x = glm::dot(Rt[0], dL_dMt[0]);
	dL_dscale->y = glm::dot(Rt[1], dL_dMt[1]);
	dL_dscale->z = glm::dot(Rt[2], dL_dMt[2]);

	dL_dMt[0] *= s.x;
	dL_dMt[1] *= s.y;
	dL_dMt[2] *= s.z;

	// Gradients of loss w.r.t. normalized quaternion
	glm::vec4 dL_dq;
	dL_dq.x = 2 * z * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * y * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * x * (dL_dMt[1][2] - dL_dMt[2][1]);
	dL_dq.y = 2 * y * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * z * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * r * (dL_dMt[1][2] - dL_dMt[2][1]) - 4 * x * (dL_dMt[2][2] + dL_dMt[1][1]);
	dL_dq.z = 2 * x * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * r * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * z * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * y * (dL_dMt[2][2] + dL_dMt[0][0]);
	dL_dq.w = 2 * r * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * x * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * y * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * z * (dL_dMt[1][1] + dL_dMt[0][0]);

	// Gradients of loss w.r.t. unnormalized quaternion
	float4* dL_drot = (float4*)(dL_drots + idx);
	*dL_drot = float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w };//dnormvdv(float4{ rot.x, rot.y, rot.z, rot.w }, float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w });
}


// for projecting flow from pixels into 3d
__device__ float3 pixelsToFlow3d(
	// mean of point (used for depth)
    const float3& p,
    const float* __restrict__ projmatrix,
    int W, int H,
    float dL_du_pix,
    float dL_dv_pix)
{
    // Undo ndc2Pix: u_pix = ((u_ndc + 1.0f) * W - 1.0f) * 0.5f  => du_pix/du_ndc = 0.5f * W
    float dL_du = dL_du_pix * 0.5f * W;
    float dL_dv = dL_dv_pix * 0.5f * H;

    float4 p_hom = transformPoint4x4(p, projmatrix);
    float inv_w = 1.0f / (p_hom.w + 1e-7f);
    float inv_w2 = inv_w * inv_w;

    float dL_dx = dL_du * inv_w;
    float dL_dy = dL_dv * inv_w;
    float dL_dw = -(dL_du * p_hom.x + dL_dv * p_hom.y) * inv_w2;

    float3 dL_dp;
    dL_dp.x = projmatrix[0] * dL_dx + projmatrix[1] * dL_dy + projmatrix[3] * dL_dw;
    dL_dp.y = projmatrix[4] * dL_dx + projmatrix[5] * dL_dy + projmatrix[7] * dL_dw;
    dL_dp.z = projmatrix[8] * dL_dx + projmatrix[9] * dL_dy + projmatrix[11] * dL_dw;
    return dL_dp;
}


// Backward pass for the conversion of scale and rotation to a
// 3D covariance matrix for each Gaussian.
__device__ void computeCov3D_conditionalBW(int idx, int W, int H, const float* projmatrix, const float3 mean,const glm::vec3 scale, const float scale_t, float mod,
    const glm::vec4 rot, const glm::vec4 rot_r, const float prefilter_var, const float t, const float *timestamp, const float opacity, bool& mask,
    const float* dL_dcov3Ds, const glm::vec3* dL_dmeans, const glm::vec2& dl_dFlow2D, float* dL_dopacity, float* dL_dts,
    glm::vec3* dL_dscales, float* dL_dscales_t,
    glm::vec4* dL_drots, glm::vec4* dL_drots_r)
{
    float dt=*timestamp-t;
	glm::mat4 S = glm::mat4(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;
	S[3][3] = mod * scale_t;

	float a = rot.x;
	float b = rot.y;
	float c = rot.z;
	float d = rot.w;

	float p = rot_r.x;
	float q = rot_r.y;
	float r = rot_r.z;
	float s = rot_r.w;

	// glm::mat4 M_l = glm::mat4(
	// 	a, -b, -c, -d,
	// 	b, a,-d, c,
	// 	c, d, a,-b,
	// 	d,-c, b, a
	// );

	// glm::mat4 M_r = glm::mat4(
	// 	p, q, r, s,
	// 	-q, p,-s, r,
	// 	-r, s, p,-q,
	// 	-s,-r, q, p
	// );

	glm::mat4 M_l = glm::mat4(
		 a,  b, -c,  d,
		-b,  a,  d,  c,
		 c, -d,  a,  b,
		-d, -c, -b,  a
	);

	glm::mat4 M_r = glm::mat4(
		p,  q, -r, -s,
		-q, p,  s, -r,
		r, -s,  p, -q,
		s,  r,  q,  p
	);
	// glm stores in column major
	glm::mat4 R = M_r * M_l;
	glm::mat4 M = S * R;

    glm::mat4 Sigma = glm::transpose(M) * M;

	float cov_t = Sigma[3][3];
	float cov_t_prefiltered = ((prefilter_var > 0.0) ? (prefilter_var + cov_t) : cov_t);
	float marginal_t = __expf(-0.5*dt*dt/cov_t_prefiltered);
	mask = marginal_t > 0.05;
	if (!mask) return;

    glm::mat3 cov11 = glm::mat3(Sigma);
    glm::vec3 cov12 = glm::vec3(Sigma[3][0],Sigma[3][1],Sigma[3][2]);

	const float* dL_dcov3D = dL_dcov3Ds + 6 * idx;

	glm::vec3 dL_dcov12 = -glm::vec3(
		dL_dcov3D[0] * cov12[0] + dL_dcov3D[1] * cov12[1]*0.5 + dL_dcov3D[2] * cov12[2]*0.5,
		dL_dcov3D[1] * cov12[0]*0.5 + dL_dcov3D[3] * cov12[1] + dL_dcov3D[4] * cov12[2]*0.5,
		dL_dcov3D[2] * cov12[0]*0.5 + dL_dcov3D[4] * cov12[1]*0.5 + dL_dcov3D[5] * cov12[2]
	) * 2.0f / cov_t;

	float dL_dcovt = (
	    cov12[0]*cov12[0]*dL_dcov3D[0]+cov12[0]*cov12[1]*dL_dcov3D[1]+
	    cov12[0]*cov12[2]*dL_dcov3D[2]+cov12[1]*cov12[1]*dL_dcov3D[3]+
	    cov12[1]*cov12[2]*dL_dcov3D[4]+cov12[2]*cov12[2]*dL_dcov3D[5]
    ) / (cov_t * cov_t);

    // from opacity
	float dL_dmarginal_t = dL_dopacity[idx] * opacity;
	dL_dopacity[idx] *= marginal_t;
	float dmarginalt_dcovt = marginal_t * dt * dt / 2 / (cov_t_prefiltered * cov_t_prefiltered);
	float dmarginalt_dt = marginal_t * dt / cov_t_prefiltered;
    dL_dcovt += dmarginalt_dcovt * dL_dmarginal_t;
    float dL_dt = dL_dmarginal_t * dmarginalt_dt;

    // from means
    glm::vec3 dL_ddeltamean = dL_dmeans[idx];
    dL_dcov12 += dL_ddeltamean / cov_t * dt;
    float dL_ddeltamean_dot_cov12 = glm::dot(dL_ddeltamean, cov12);
    dL_dcovt += -dL_ddeltamean_dot_cov12 / (cov_t*cov_t) * dt;
    dL_dt += -dL_ddeltamean_dot_cov12 / cov_t;
    dL_dts[idx] += dL_dt;


	// 3d covariance from all the above
    glm::mat4 dL_dSigma = glm::mat4(
		dL_dcov3D[0], 0.5f * dL_dcov3D[1], 0.5f * dL_dcov3D[2], 0.5f * dL_dcov12[0],
		0.5f * dL_dcov3D[1], dL_dcov3D[3], 0.5f * dL_dcov3D[4], 0.5f * dL_dcov12[1],
		0.5f * dL_dcov3D[2], 0.5f * dL_dcov3D[4], dL_dcov3D[5], 0.5f * dL_dcov12[2],
		0.5f * dL_dcov12[0], 0.5f * dL_dcov12[1], 0.5f * dL_dcov12[2], dL_dcovt
	);

	// Flow gradient in 3d -> 3d covariance which is added to the above matrix

	const float3 delta_mean = {
		dt * cov12.x / cov_t,
		dt * cov12.y / cov_t,
		dt * cov12.z / cov_t
	};

	const float3 mean_now = {mean.x+delta_mean.x, mean.y+delta_mean.y, mean.z+delta_mean.z};

	// forward flow = -2 * J * (cov12/cov_t) (see centreVelocity negation and *2.0f in forward.cu)
	float3 dl_dFlow3D_t= pixelsToFlow3d(mean_now,projmatrix,W,H,-2.0f*dl_dFlow2D.x,-2.0f*dl_dFlow2D.y);


	float inv_cov_t = 1.0f / (cov_t + 1e-6f);


	glm::vec3 flow_dcov12 = glm::vec3(
		0.5*dl_dFlow3D_t.x * inv_cov_t,
		0.5*dl_dFlow3D_t.y * inv_cov_t,
		0.5*dl_dFlow3D_t.z * inv_cov_t
	);

	float flow_dcovt = -(dl_dFlow3D_t.x*cov12[0]+dl_dFlow3D_t.y*cov12[1]+dl_dFlow3D_t.z*cov12[2])*inv_cov_t*inv_cov_t;

	// add these gradients to the covariance gradient matrix
	dL_dSigma += glm::mat4(
		0.0f, 0.0f, 0.0f, flow_dcov12[0],
		0.0f, 0.0f, 0.0f, flow_dcov12[1],
		0.0f, 0.0f, 0.0f, flow_dcov12[2],
		flow_dcov12[0], flow_dcov12[1], flow_dcov12[2],flow_dcovt
	);

	// Compute loss gradient w.r.t. matrix M
	// dSigma_dM = 2 * M
	glm::mat4 dL_dM = 2.0f * M * dL_dSigma;

	glm::mat4 Rt = glm::transpose(R);
	glm::mat4 dL_dMt = glm::transpose(dL_dM);

	// Gradients of loss w.r.t. scale
	glm::vec3* dL_dscale = dL_dscales + idx;
	dL_dscale->x = glm::dot(Rt[0], dL_dMt[0]);
	dL_dscale->y = glm::dot(Rt[1], dL_dMt[1]);
	dL_dscale->z = glm::dot(Rt[2], dL_dMt[2]);
	dL_dscales_t[idx] = glm::dot(Rt[3], dL_dMt[3]);

	dL_dMt[0] *= mod * scale.x;
	dL_dMt[1] *= mod * scale.y;
	dL_dMt[2] *= mod * scale.z;
	dL_dMt[3] *= mod * scale_t;

	glm::mat4 dL_dml_t = dL_dMt * M_r;
// 	dL_dml_t = glm::transpose(dL_dml_t);
    glm::vec4 dL_drot(0.0f);
	// dL_drot.x = dL_dml_t[0][0] + dL_dml_t[1][1] + dL_dml_t[2][2] + dL_dml_t[3][3];
	// dL_drot.y = dL_dml_t[0][1] - dL_dml_t[1][0] + dL_dml_t[2][3] - dL_dml_t[3][2];
	// dL_drot.z = dL_dml_t[0][2] - dL_dml_t[1][3] - dL_dml_t[2][0] + dL_dml_t[3][1];
	// dL_drot.w = dL_dml_t[0][3] + dL_dml_t[1][2] - dL_dml_t[2][1] - dL_dml_t[3][0];
	dL_drot.x = dL_dml_t[0][0] + dL_dml_t[1][1] + dL_dml_t[2][2] + dL_dml_t[3][3];
	dL_drot.y = -dL_dml_t[0][1] + dL_dml_t[1][0] - dL_dml_t[2][3] + dL_dml_t[3][2];
	dL_drot.z = dL_dml_t[0][2] - dL_dml_t[1][3] - dL_dml_t[2][0] + dL_dml_t[3][1];
	dL_drot.w = -dL_dml_t[0][3] - dL_dml_t[1][2] + dL_dml_t[2][1] + dL_dml_t[3][0];

    glm::mat4 dL_dmr_t = M_l * dL_dMt;
    glm::vec4 dL_drot_r(0.0f);
	// dL_drot_r.x = dL_dmr_t[0][0] + dL_dmr_t[1][1] + dL_dmr_t[2][2] + dL_dmr_t[3][3];
	// dL_drot_r.y = -dL_dmr_t[0][1] + dL_dmr_t[1][0] + dL_dmr_t[2][3] - dL_dmr_t[3][2];
	// dL_drot_r.z = -dL_dmr_t[0][2] - dL_dmr_t[1][3] + dL_dmr_t[2][0] + dL_dmr_t[3][1];
	// dL_drot_r.w = -dL_dmr_t[0][3] + dL_dmr_t[1][2] - dL_dmr_t[2][1] + dL_dmr_t[3][0];
	dL_drot_r.x = dL_dmr_t[0][0] + dL_dmr_t[1][1] + dL_dmr_t[2][2] + dL_dmr_t[3][3];
	dL_drot_r.y = -dL_dmr_t[0][1] + dL_dmr_t[1][0] + dL_dmr_t[2][3] - dL_dmr_t[3][2];
	dL_drot_r.z = dL_dmr_t[0][2] + dL_dmr_t[1][3] - dL_dmr_t[2][0] - dL_dmr_t[3][1];
	dL_drot_r.w = dL_dmr_t[0][3] - dL_dmr_t[1][2] + dL_dmr_t[2][1] - dL_dmr_t[3][0];

    dL_drots[idx] = dL_drot;
    dL_drots_r[idx] = dL_drot_r;
}



// Backward pass of the preprocessing steps, except
// for the covariance computation and inversion
// (those are handled by a previous kernel call)
template<int C>
__global__ void preprocessCUDABW(
	int P, int D, int D_t, int M,int W,int H,
	const float3* means,
	const int* radii,
	const float* shs_dc,
	const float* shs_ac,
	const float* ts,
	const float* opacities,
	const int8_t *clamped,
	const uint32_t* tiles_touched,
	const glm::vec3* scales,
	const float* scales_t,
	const glm::vec4* rotations,
	const glm::vec4* rotations_r,
	const float prefilter_var,
	const float scale_modifier,
	const float* proj,
	const glm::vec3* campos,
	const float *timestamp,
	const float time_duration,
	const bool rot_4d, const int gaussian_dim, const bool force_sh_3d,
	const float3* dL_dmean2D,
	const float* dl_dflows,
	glm::vec3* dL_dmeans,
	float* dL_dcolor,
	float* dL_dcov3D,
	float* dL_dsh_dc,
	float* d_ac,
	float* dL_dts,
	glm::vec3* dL_dscale,
	float* dL_dscale_t,
	glm::vec4* dL_drot,
	glm::vec4* dL_drot_r,
	float* dL_dopacity)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;
    if (tiles_touched[idx] == 0) return;

	float3 m = means[idx];

	// Taking care of gradients from the screenspace points
	float4 m_hom = transformPoint4x4(m, proj);
	float m_w = 1.0f / (m_hom.w + 0.0000001f);

	float3 d_mean2D = dL_dmean2D[idx];
	
	// Compute loss gradient w.r.t. 3D means due to gradients of 2D means
	// from rendering procedure
	glm::vec3 dL_dmean;
	float mul1 = (proj[0] * m.x + proj[4] * m.y + proj[8] * m.z + proj[12]) * m_w * m_w;
	float mul2 = (proj[1] * m.x + proj[5] * m.y + proj[9] * m.z + proj[13]) * m_w * m_w;
	dL_dmean.x = (proj[0] * m_w - proj[3] * mul1) * d_mean2D.x + (proj[1] * m_w - proj[3] * mul2) * d_mean2D.y;
	dL_dmean.y = (proj[4] * m_w - proj[7] * mul1) * d_mean2D.x + (proj[5] * m_w - proj[7] * mul2) * d_mean2D.y;
	dL_dmean.z = (proj[8] * m_w - proj[11] * mul1) * d_mean2D.x + (proj[9] * m_w - proj[11] * mul2) * d_mean2D.y;

	// flow is the derivative of the 2d mean vs time
	// dl_dflows is the derivative of the loss vs flow in 2d
	// here we convert this into a 3d flow gradient, i.e. loss of (derivative of 3d mean vs time)
	// n.b. this affects the rotation (as that is what changes the mean over time)
	// so convert that to 3d first by unprojecting it at depth of m_w (i.e. so that the flow 3d is at
	// the same depth scale as the gaussian mean and oriented with the 3d coordinate system)

	glm::vec2 dl_dFlow2D = { dl_dflows[2 * idx], dl_dflows[2 * idx + 1] };


	// That's the second part of the mean gradient. Previous computation
	// of cov2D and following SH conversion also affects it.
	dL_dmeans[idx] += dL_dmean;
	// Compute gradient updates due to computing colors from SHs
	if (shs_dc && shs_ac){
		if (gaussian_dim == 3 || force_sh_3d){
			computeColorFromSH(idx, D, M, (glm::vec3*)means, *campos, shs_dc,shs_ac, clamped, (glm::vec3*)dL_dcolor, (glm::vec3*)dL_dmeans, (glm::vec3*)dL_dsh_dc, (glm::vec3*)d_ac);
		}else{
		    computeColorFromSH_4D(idx, D, D_t, M, (glm::vec3*)means, *campos,
		             shs_dc, shs_ac, clamped, ts, timestamp, time_duration,
		             (glm::vec3*)dL_dcolor, (glm::vec3*)dL_dmeans, (glm::vec3*)dL_dsh_dc, (glm::vec3*)d_ac, dL_dts);
		}

	}
	// Compute gradient updates due to computing covariance from scale/rotation
	if (scales){
		if (rot_4d){
            bool time_mask=true;
            computeCov3D_conditionalBW(idx, W,H, proj, m, scales[idx], scales_t[idx], scale_modifier,
                rotations[idx], rotations_r[idx], prefilter_var, ts[idx], timestamp, opacities[idx], time_mask,
                dL_dcov3D, dL_dmeans,dl_dFlow2D, dL_dopacity, dL_dts, dL_dscale, dL_dscale_t, dL_drot, dL_drot_r);
            if (!time_mask) return;
		}else{
			computeCov3D(idx, scales[idx], scale_modifier, rotations[idx], dL_dcov3D, dL_dscale, dL_drot);
			if (gaussian_dim == 4){
				// TODO: marginal opacity
			}
		}

	}
}

// Backward version of the rendering procedure.
template <uint32_t C>
__global__ void  __maxnreg__(40)
renderCUDABW(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ colors,
	const float* __restrict__ depths,
	const float* __restrict__ flows_2d,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	const float* __restrict__ dL_depths,
	const float* __restrict__ dL_masks,
	const float* __restrict__ dL_dpix_flow,
	float3* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	float* __restrict__ dL_dflows)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float collected_depths[BLOCK_SIZE];
	__shared__ float collected_flows[2*BLOCK_SIZE];

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors. 
	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;

	// We start from the back. The ID of the last contributing
	// Gaussian is known from each pixel from the forward.
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	float accum_rec[C] = { 0 };
	float accum_flow_rec[2] = { 0 };
	float dL_dpixel[C] = { 0 };
	float dL_dflow[2] = { 0 };
	float dL_depth = 0;
	float dL_mask = 0;
	float bg_dot_dpixel = 0;

	float accum_depth_rec = 0;
	float accum_mask_rec = 0;
	if (inside){
		for (int i = 0; i < C; i++){
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];
			bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
		}
		for (int i = 0; i < 2; i++){
			dL_dflow[i] = dL_dpix_flow[i * H * W + pix_id];
		}
		dL_depth = dL_depths[pix_id];
		dL_mask = dL_masks[pix_id];
	}

	float last_alpha = 0;
	float last_color[C] = { 0 };
	float last_flow[2] = { 0 };
	float last_depth = 0;

	// Gradient of pixel coordinate w.r.t. normalized 
	// screen-space viewport corrdinates (-1 to 1)
	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	// Traverse all Gaussians
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_depths[block.thread_rank()] = depths[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			for (int i = 0; i < C; i++)
				collected_colors[i * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + i];
			for (int i = 0; i < 2; i++)
				collected_flows[i * BLOCK_SIZE + block.thread_rank()] = flows_2d[coll_id * 2 + i];
		}
		block.sync();

		// Iterate over Gaussians
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current Gaussian ID. Skip, if this one
			// is behind the last contributor for this pixel.
			contributor--;
			if (contributor >= last_contributor)
				continue;

			// Compute blending values, as before.
			const float2 xy = collected_xy[j];
			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			const float4 con_o = collected_conic_opacity[j];
			const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			const float G = exp(power);
			const float alpha = min(0.99f, con_o.w * G);
			if (alpha < 1.0f / 255.0f)
				continue;

			const float inv_neg_alpha = 1.f / (1.f - alpha);
			T = T * inv_neg_alpha;
			const float dchannel_dcolor = alpha * T;

			// Propagate gradients to per-Gaussian colors and keep
			// gradients w.r.t. alpha (blending factor for a Gaussian/pixel
			// pair).
			float dL_dalpha = 0.0f;
			const int global_id = collected_id[j];
			for (int ch = 0; ch < C; ch++)
			{
				const float c = collected_colors[ch * BLOCK_SIZE + j];
				// Update last color (to be used in the next iteration)
				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
				last_color[ch] = c;

				const float dL_dchannel = dL_dpixel[ch];
				dL_dalpha += (c - accum_rec[ch]) * dL_dchannel;
				// Update the gradients w.r.t. color of the Gaussian. 
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Gaussian.
				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
			}
			for (int ch = 0; ch < 2; ch++)
			{
				// flow of gaussian
				const float flow = collected_flows[ch * BLOCK_SIZE + j];

				// derivative of flow w.r.t. pixel (from flow loss)				
				const float dL_dchannelflow = dL_dflow[ch];
				// Update the gradients w.r.t. optical flow of the Gaussian.
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Gaussian.
				// forward normalises flow by (1 - T_final)
				atomicAdd(&(dL_dflows[global_id * 2 + ch]), dchannel_dcolor * dL_dchannelflow / max(1.0f - T_final, 1e-6f));
			}

			// Propagate gradients to per-Gaussian depths
			const float c_d = collected_depths[j];
			accum_depth_rec = last_alpha * last_depth + (1.f - last_alpha) * accum_depth_rec;
			last_depth = c_d;
			dL_dalpha += ((c_d - accum_depth_rec) * dL_depth);

			// Propagate gradients from masks
			accum_mask_rec = last_alpha + (1.f - last_alpha) * accum_mask_rec;
			dL_dalpha += ((1.0 - accum_mask_rec) * dL_mask);

			dL_dalpha *= T;
			// Update last alpha (to be used in the next iteration)
			last_alpha = alpha;


			// Account for fact that alpha also influences how much of
			// the background color is added if nothing left to blend
			dL_dalpha += (-T_final *inv_neg_alpha) * bg_dot_dpixel;


			// Helpful reusable temporary variables
			const float dL_dG = con_o.w * dL_dalpha;
			const float gdx = G * d.x;
			const float gdy = G * d.y;
			const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
			const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;

			// Update gradients w.r.t. 2D mean position of the Gaussian
			atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx * ddelx_dx);
			atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely * ddely_dy);
			atomicAdd(&dL_dmean2D[global_id].z, dL_depth * dchannel_dcolor);

			// Update gradients w.r.t. 2D covariance (2x2 matrix, symmetric)
			atomicAdd(&dL_dconic2D[global_id].x, -0.5f * gdx * d.x * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].y, -0.5f * gdx * d.y * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].w, -0.5f * gdy * d.y * dL_dG);

			// Update gradients w.r.t. opacity of the Gaussian
			atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha);
		}
	}
}

void BACKWARD::preprocess(
	int P, int D, int D_t, int M,int W, int H,
	const float3* means3D,
	const int* radii,
	const float* shs_dc,
	const float* shs_ac,
	const float* ts,
	const float* opacities,
	const int8_t *clamped,
	const uint32_t* tiles_touched,
	const glm::vec3* scales,
	const float* scales_t,
	const glm::vec4* rotations,
	const glm::vec4* rotations_r,
	const float scale_modifier,
	const float* cov3Ds,
	const float prefilter_var,
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	const glm::vec3* campos,
	const float *timestamp,
	const float time_duration,
	const bool rot_4d, const int gaussian_dim, const bool force_sh_3d,
	const float3* dL_dmean2D,
	const float* dL_dconic,
	const float* dl_dflows,
	glm::vec3* dL_dmean3D,
	float* dL_dcolor,
	float* dL_dcov3D,
	float* dL_dsh_dc,
	float* d_ac,
	float* dL_dts,
	glm::vec3* dL_dscale,
	float* dL_dscale_t,
	glm::vec4* dL_drot,
	glm::vec4* dL_drot_r,
	float* dL_dopacity)
{
	// Propagate gradients for the path of 2D conic matrix computation. 
	// Somewhat long, thus it is its own kernel rather than being part of 
	// "preprocess". When done, loss gradient w.r.t. 3D means has been
	// modified and gradient w.r.t. 3D covariance matrix has been computed.	
	computeCov2DCUDA << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		radii,
		cov3Ds,
		focal_x,
		focal_y,
		tan_fovx,
		tan_fovy,
		viewmatrix,
		dL_dconic,
		dL_dmean2D,
		(float3*)dL_dmean3D,
		dL_dcov3D);

	// Propagate gradients for remaining steps: finish 3D mean gradients,
	// propagate color gradients to SH (if desireD), propagate 3D covariance
	// matrix gradients to scale and rotation.
	// propogage flow gradients to rotation gradients in here
	preprocessCUDABW<NUM_CHANNELS> << < (P + 255) / 256, 256 >> > (
		P, D, D_t, M, W, H,
		(float3*)means3D,
		radii,
		shs_dc,
		shs_ac,
		ts,
		opacities,
		clamped,
		tiles_touched,
		(glm::vec3*)scales,
		scales_t,
		(glm::vec4*)rotations,
		(glm::vec4*)rotations_r,
		prefilter_var,
		scale_modifier,
		projmatrix,
		campos,
		timestamp,
		time_duration,
		rot_4d, gaussian_dim, force_sh_3d,
		(float3*)dL_dmean2D,
		dl_dflows,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh_dc,
		d_ac,
		dL_dts,
		dL_dscale,
		dL_dscale_t,
		dL_drot,
		dL_drot_r,
		dL_dopacity);
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float* bg_color,
	const float2* means2D,
	const float4* conic_opacity,
	const float* colors,
	const float* depths,
	const float* flows_2d,
	const float* final_Ts,
	const uint32_t* n_contrib,
	const float* dL_dpixels,
	const float* dL_depths,
	const float* dL_masks,
	const float* dL_dpix_flow,
	float3* dL_dmean2D,
	float4* dL_dconic2D,
	float* dL_dopacity,
	float* dL_dcolors,
	float* dL_dflows)
{
	renderCUDABW<NUM_CHANNELS> << <grid, block >> >(
		ranges,
		point_list,
		W, H,
		bg_color,
		means2D,
		conic_opacity,
		colors,
		depths,
		flows_2d,
		final_Ts,
		n_contrib,
		dL_dpixels,
		dL_depths,
		dL_masks,
		dL_dpix_flow,
		dL_dmean2D,
		dL_dconic2D,
		dL_dopacity,
		dL_dcolors,
		dL_dflows
		);
}