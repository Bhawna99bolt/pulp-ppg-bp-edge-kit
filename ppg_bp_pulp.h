/* Copyright (c) 2026 Bhawna Ahirwar | MIT License */
#ifndef PPG_BP_PULP_H
#define PPG_BP_PULP_H
#include <stdint.h>
#include <stddef.h>
#define PPG_BP_FS 125
#define PPG_BP_WINDOW_SAMPLES 625
#define PPG_BP_Q15 32768
#define PPG_BP_DW_BITS 4
#define PPG_BP_PW_BITS 8
static const int16_t ppg_bp_dw_weights_q[18] = {7, 7, 7, 7, -7, -7, -7, -7, -7, 7, 7, 7, 7, -7, -7, -7, -7, -7};
static const int16_t ppg_bp_pw_weights_q[18] = {127, -127, -127, 127, -127, -127, 127, -127, -127, 127, -127, -127, 127, -127, -127, 127, -127, -127};
typedef struct { int32_t theta_q15[2]; int32_t p_q15[2][2]; } ppg_bp_rls_t;
typedef struct { uint8_t accept; uint16_t peak_count; uint32_t motion_kurtosis_q8; } ppg_bp_sqa_t;
static inline int32_t ppg_bp_sat32(int64_t x) {
  return x > INT32_MAX ? INT32_MAX : (x < INT32_MIN ? INT32_MIN : (int32_t)x);
}
static inline int32_t ppg_bp_round_div(int64_t n, int32_t d) {
  if (d == 0) return 0;
  return (int32_t)(n >= 0 ? (n + d/2)/d : -((-n + d/2)/d));
}
static inline int32_t ppg_bp_rls_predict(const ppg_bp_rls_t *s, int32_t x_q15) {
  return ppg_bp_sat32((int64_t)s->theta_q15[0] + ppg_bp_round_div((int64_t)s->theta_q15[1]*x_q15, PPG_BP_Q15));
}
static inline void ppg_bp_rls_init(ppg_bp_rls_t *s) {
  s->theta_q15[0]=0; s->theta_q15[1]=0;
  s->p_q15[0][0]=8*PPG_BP_Q15; s->p_q15[0][1]=0;
  s->p_q15[1][0]=0; s->p_q15[1][1]=8*PPG_BP_Q15;
}
static inline void ppg_bp_rls_update(ppg_bp_rls_t *s, int32_t x_q15, int32_t target_q15, int32_t lambda_q15) {
  int32_t x[2]={PPG_BP_Q15,x_q15}, px[2], k[2], old[2][2], denom, err;
  int32_t pred=ppg_bp_rls_predict(s,x_q15); int i,j;
  if(lambda_q15<=0 || lambda_q15>PPG_BP_Q15) return;
  for(i=0;i<2;i++) for(j=0;j<2;j++) old[i][j]=s->p_q15[i][j];
  for(i=0;i<2;i++) px[i]=ppg_bp_round_div((int64_t)old[i][0]*x[0]+(int64_t)old[i][1]*x[1],PPG_BP_Q15);
  denom=lambda_q15+ppg_bp_round_div((int64_t)x[0]*px[0]+(int64_t)x[1]*px[1],PPG_BP_Q15);
  if(denom<=0) return;
  for(i=0;i<2;i++) k[i]=ppg_bp_round_div((int64_t)px[i]*PPG_BP_Q15,denom);
  err=target_q15-pred;
  for(i=0;i<2;i++) s->theta_q15[i]=ppg_bp_sat32((int64_t)s->theta_q15[i]+ppg_bp_round_div((int64_t)k[i]*err,PPG_BP_Q15));
  { int32_t np[2][2];
    for(i=0;i<2;i++) for(j=0;j<2;j++) {
      int32_t xp=ppg_bp_round_div((int64_t)old[0][j]*x[0]+(int64_t)old[1][j]*x[1],PPG_BP_Q15);
      int64_t v=(int64_t)old[i][j]-ppg_bp_round_div((int64_t)k[i]*xp,PPG_BP_Q15);
      np[i][j]=ppg_bp_sat32((v*PPG_BP_Q15)/lambda_q15);
    }
    s->p_q15[0][0]=np[0][0]; s->p_q15[1][1]=np[1][1];
    s->p_q15[0][1]=s->p_q15[1][0]=ppg_bp_round_div((int64_t)np[0][1]+np[1][0],2);
  }
}
/* SQA policy thresholds; caller computes integer morphology descriptors. */
static inline uint8_t ppg_bp_sqa_accept(uint16_t peaks, uint16_t amplitude, uint32_t kurtosis_q8) {
  return (uint8_t)(peaks >= 3u && peaks <= 12u && amplitude >= 12u && kurtosis_q8 <= 1200u);
}
#endif /* PPG_BP_PULP_H */
