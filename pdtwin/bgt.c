/* Basal ganglia-thalamic (BGT) network, port of bgn_init.m / bgn_step.m (10 cells per nucleus).
 * Order of operations and forward-Euler scheme follow the MATLAB source line by line.
 * With noise_sd = 0 and default parameters it is the original model. */
#include <math.h>
#include <string.h>
#include <stdint.h>
#define N 10
#define L 16            /* cells padded to whole vectors; entries N..L-1 are never read by the network */
#define CP(d,s) memcpy(d,s,N*sizeof(double))
/* Vectorisable exp: 2^k * exp(r), |r|<=ln2/2, degree-11 Taylor (rel. error < 1e-15). */
static inline double vexp(double x){
  x=x<-700?-700:x; x=x>700?700:x;
  double kd=x*1.4426950408889634+6755399441055744.0; int64_t ki; memcpy(&ki,&kd,8); kd-=6755399441055744.0;
  double r=(x-kd*6.93147180369123816490e-01)-kd*1.90821492927058770002e-10;
  double p=1+r*(1+r*(1./2+r*(1./6+r*(1./24+r*(1./120+r*(1./720+r*(1./5040+r*(1./40320+r*(1./362880+r*(1./3628800+r*(1./39916800)))))))))));
  int64_t b=(int64_t)((uint64_t)(ki+1023)<<52); double q; memcpy(&q,&b,8); return p*q; }
#define F(k) _Pragma("omp simd") for(int k=0;k<L;k++)
typedef struct {
  double I_stn, I_gpe, I_gpi;                     /* applied currents */
  double g_gesn, g_snge, g_gege, g_sngi, g_gegi;  /* synaptic conductances gsyn(1..5) */
  double g_gith;                                  /* gsyn(6) */
  double gahp_stn, gt_stn, gca_stn;               /* STN burst currents */
  double noise_sd, noise_tau;                     /* OU current to STN (extension, default 0) */
  double shared;                                  /* fraction of OU variance common to all STN cells */
} P;
typedef struct { uint64_t s; int has; double z; } R;
static double u01(R*r){ r->s+=0x9E3779B97F4A7C15ULL; uint64_t z=r->s; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;
  z=(z^(z>>27))*0x94D049BB133111EBULL; z^=z>>31; return ((z>>11)+0.5)/9007199254740992.0; }
static double gauss(R*r){ if(r->has){r->has=0;return r->z;} double a=sqrt(-2*log(u01(r))),b=6.283185307179586*u01(r);
  r->has=1; r->z=a*sin(b); return a*cos(b); }
#define SG(x) (1.0/(1.0+vexp(x)))
/* v0[4*N]: initial thal, STN, GPe, GPi voltage; r[N]: GPe heterogeneity; Istim,dbs length T.
 * out_* length T/dec: population means averaged over blocks of dec steps (out_syn: sampled).
 * full: optional T*4*N voltages.
 * sg[N]: per-cell multiplier of the DBS current in STN (all 1 = original model).
 * cx: optional extra current common to all STN cells, length T (cortical beta bursts); NULL = none.
 * state: optional buffer of BGT_NSTATE doubles; state[0]!=0 on entry resumes from it; it is always updated on
 * exit, and in this mode exactly T steps are taken (chunked runs reproduce one long run). */
#define NARR 27
#define BGT_NSTATE (5+NARR*N)
int bgt_run(const P*p,int T,double dt,const double*v0,const double*r_,const double*Istim,const double*dbs,
            uint64_t seed,int dec,float*out_gi,float*out_sn,float*out_ge,float*out_syn,float*spk,double*full,double*state,const double*sg_,const double*cx){
  double r[L]={0},sg[L]={0};CP(r,r_);CP(sg,sg_);
  double V1[L]={0},V2[L]={0},V3[L]={0},V4[L]={0},S2[L]={0},S3[L]={0},S4[L]={0},Z2[L]={0},Z4[L]={0},CA2[L]={0},CA3[L]={0},CA4[L]={0};
  double N2[L]={0},N3[L]={0},N4[L]={0},H1[L]={0},H2[L]={0},H3[L]={0},H4[L]={0},R1[L]={0},R2[L]={0},R3[L]={0},R4[L]={0},C2[L]={0},ou[L]={0},ouS=0;
  CP(V1,v0);CP(V2,v0+N);CP(V3,v0+2*N);CP(V4,v0+3*N);
  F(k){N2[k]=SG(-(V2[k]+32)/8);N3[k]=SG(-(V3[k]+50)/14);N4[k]=SG(-(V4[k]+50)/14);
    H1[k]=SG((V1[k]+41)/4);H2[k]=SG((V2[k]+39)/3.1);H3[k]=SG((V3[k]+58)/12);H4[k]=SG((V4[k]+58)/12);
    R1[k]=SG((V1[k]+84)/4);R2[k]=SG((V2[k]+67)/2);R3[k]=SG((V3[k]+70)/2);R4[k]=SG((V4[k]+70)/2);C2[k]=SG(-(V2[k]+20)/8);}
  double*arr[NARR]={V1,V2,V3,V4,S2,S3,S4,Z2,Z4,CA2,CA3,CA4,N2,N3,N4,H1,H2,H3,H4,R1,R2,R3,R4,C2,ou,0,0};
  const double kb=1/(1+exp(4.0)),up2=0.43/(5*exp(-1.0))/dt,up4=0.3/(5*exp(-1.0))/dt;
  R g={seed,0,0}; int64_t t0=0;
  if(state&&state[0]!=0){for(int a=0;a<25;a++)CP(arr[a],state+5+a*N);ouS=state[1];memcpy(&g.s,state+2,8);t0=(int64_t)state[3];} int nd=10; double ea=exp(-dt*nd/p->noise_tau),eb=p->noise_sd*sqrt(1-ea*ea);
  double sh=sqrt(p->shared),ind=sqrt(1-p->shared); int o=0; double acc[4]={0};
  memset(spk,0,4*sizeof(float));
  for(int i=0;i<T;i++){
    {double a=0,b=0,c=0,d=0;_Pragma("omp simd reduction(+:a,b,c)")for(int k=0;k<N;k++){a+=V4[k];b+=V2[k];c+=V3[k];}
      if(i%dec==0)for(int k=0;k<N;k++){int kp=(k+1)%N;d+=0.5*p->g_gesn*(V2[k]+85)*(S3[k]+S3[kp]);}
      acc[0]+=a;acc[1]+=b;acc[2]+=c; if(i%dec==0)acc[3]=d;
      if(i%dec==dec-1||i==T-1){double q=1.0/(N*(i%dec+1));out_gi[o]=acc[0]*q;out_sn[o]=acc[1]*q;out_ge[o]=acc[2]*q;out_syn[o]=acc[3]/N;o++;memset(acc,0,sizeof acc);}}
    if(full){double*f=full+(size_t)i*4*N;CP(f,V1);CP(f+N,V2);CP(f+2*N,V3);CP(f+3*N,V4);}
    if(!state&&i==T-1)break;
    if(!(V2[0]==V2[0])||fabs(V4[0])>1e4)return 1;
    if(p->noise_sd>0&&(i+t0)%nd==0){g.has=0;ouS=ouS*ea+eb*gauss(&g);for(int k=0;k<N;k++)ou[k]=ou[k]*ea+eb*gauss(&g);}
    double S21[L]={0},S31[L]={0},S32[L]={0};
    for(int k=0;k<N;k++){S21[k]=S2[(k+N-1)%N];S31[k]=S3[(k+1)%N];S32[k]=S3[(k+N-2)%N];}
    double W1[L]={0},W2[L]={0},W3[L]={0},W4[L]={0}; const double Is=Istim[state?i:i+1],Id=dbs[i],Ix=cx?cx[i]:0;
    F(k){ /* thalamus */
      double V=V1[k],m=SG(-(V+37)/7),h=SG((V+41)/4),pp=SG(-(V+60)/6.2),rr=SG((V+84)/4);
      double th=1/(0.128*vexp(-(V+46)/18)+4*SG(-(V+23)/5)),tr=0.15*(28+vexp(-(V+25)/10.5));
      double q=0.75*(1-H1[k]);
      double I=0.05*(V+70)+3*m*m*m*H1[k]*(V-50)+5*q*q*q*q*(V+75)+5*pp*pp*R1[k]*V+1.4*p->g_gith*(V+85)*S4[k];
      W1[k]=V+dt*(-I+Is);H1[k]+=dt*(h-H1[k])/th;R1[k]+=dt*(rr-R1[k])/tr;}
    F(k){ /* STN */
      double V=V2[k],m=SG(-(V+30)/15),n=SG(-(V+32)/8),h=SG((V+39)/3.1),a=SG(-(V+63)/7.8),b=SG(-(R2[k]-0.4)/0.1)-kb;
      double rr=SG((V+67)/2),c=SG(-(V+20)/8),tn=1+100*SG((V+80)/26),th=1+500*SG((V+57)/3),tr=7.1+17.5*SG((V-68)/2.2),tc=1+10*SG((V+80)/26);
      double n4=N2[k]*N2[k];n4*=n4;
      double It=p->gt_stn*a*a*a*b*b*(V-140),Ica=p->gca_stn*C2[k]*C2[k]*(V-140);
      double I=2.25*(V+60)+45*n4*(V+80)+37*m*m*m*H2[k]*(V-55)+It+Ica+p->gahp_stn*(V+80)*CA2[k]/(CA2[k]+15)+0.5*p->g_gesn*(V+85)*(S3[k]+S31[k]);
      W2[k]=V+dt*(-I+p->I_stn+Id*sg[k]+sh*ouS+ind*ou[k]+Ix);
      N2[k]+=dt*0.75*(n-N2[k])/tn;H2[k]+=dt*0.75*(h-H2[k])/th;R2[k]+=dt*0.2*(rr-R2[k])/tr;
      CA2[k]+=dt*3.75e-5*(-Ica-It-22.5*CA2[k]);C2[k]+=dt*0.08*(c-C2[k])/tc;}
    double SN[L]={0},GE[L]={0};F(k){SN[k]=S2[k]+S21[k];}
    F(k){ /* GPi first: uses S3 before its update for S31,S32 (already copied) */
      double V=V4[k],m=SG(-(V+37)/10),n=SG(-(V+50)/14),h=SG((V+58)/12),a=SG(-(V+57)/2),s=SG(-(V+35)/2),rr=SG((V+70)/2),t=0.05+0.27*SG((V+40)/12);
      double n4=N4[k]*N4[k];n4*=n4;double It=0.5*a*a*a*R4[k]*(V-120),Ica=0.15*s*s*(V-120);
      double I=0.1*(V+65)+30*n4*(V+80)+120*m*m*m*H4[k]*(V-55)+It+Ica+10*(V+80)*CA4[k]/(CA4[k]+10)+0.5*p->g_sngi*V*SN[k]+0.5*p->g_gegi*(V+85)*(S31[k]+S32[k]);
      W4[k]=V+dt*(-I+p->I_gpi);N4[k]+=dt*0.1*(n-N4[k])/t;H4[k]+=dt*0.05*(h-H4[k])/t;R4[k]+=dt*(rr-R4[k])/30;CA4[k]+=dt*1e-4*(-Ica-It-15*CA4[k]);}
    F(k){ /* GPe */
      double V=V3[k],m=SG(-(V+37)/10),n=SG(-(V+50)/14),h=SG((V+58)/12),a=SG(-(V+57)/2),s=SG(-(V+35)/2),rr=SG((V+70)/2),t=0.05+0.27*SG((V+40)/12);
      double n4=N3[k]*N3[k];n4*=n4;double It=0.5*a*a*a*R3[k]*(V-120),Ica=0.15*s*s*(V-120);
      double I=0.1*(V+65)+30*n4*(V+80)+120*m*m*m*H3[k]*(V-55)+It+Ica+10*(V+80)*CA3[k]/(CA3[k]+10)+0.5*p->g_snge*V*SN[k]+0.5*p->g_gege*(V+85)*(S31[k]+S32[k]);
      W3[k]=V+dt*(-I+p->I_gpe+r[k]);N3[k]+=dt*0.1*(n-N3[k])/t;H3[k]+=dt*0.05*(h-H3[k])/t;R3[k]+=dt*(rr-R3[k])/30;CA3[k]+=dt*1e-4*(-Ica-It-15*CA3[k]);
      S3[k]+=dt*(2*(1-S3[k])*SG(-(V-20+57)/2)-0.04*S3[k]);}
    for(int k=0;k<N;k++){
      double u=(V2[k]<-10&&W2[k]>-10)?(spk[1]++,up2):0; S2[k]+=dt*Z2[k]; Z2[k]+=dt*(u-2.0/5*Z2[k]-S2[k]/25);
      u=(V4[k]<-10&&W4[k]>-10)?(spk[3]++,up4):0; S4[k]+=dt*Z4[k]; Z4[k]+=dt*(u-2.0/5*Z4[k]-S4[k]/25);
      if(V3[k]<-10&&W3[k]>-10)spk[2]++; if(V1[k]<-10&&W1[k]>-10)spk[0]++;}
    CP(V1,W1);CP(V2,W2);CP(V3,W3);CP(V4,W4);
  }
  if(state){state[0]=1;state[1]=ouS;memcpy(state+2,&g.s,8);state[3]=(double)(t0+T);for(int a=0;a<25;a++)CP(state+5+a*N,arr[a]);}
  return 0;}
