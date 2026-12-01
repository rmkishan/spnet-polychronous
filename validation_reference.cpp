// Compact, deterministic reference stepper using the operation order in spnet.cpp.
#include <array>
#include <iomanip>
#include <iostream>
#include <vector>
constexpr int N=4, NE=3, M=2, D=2, CAP=32;
int post[N][M]={{1,2},{2,3},{0,1},{0,1}};
int delays[N][D][M]={{{0},{1}},{{0},{1}},{{0},{1}},{{0,1},{0}}};
int dl[N][D]={{1,1},{1,1},{1,1},{2,0}};
float a[N]={.02f,.02f,.02f,.1f}, d[N]={8,8,8,2};
float s[N][M]={{6,6},{6,6},{6,6},{-5,-5}}, sd[N][M]={};
float ltp[N][1001+D]={}, ltd[N]={}, v[N]={30,-65,-65,-65}, u[N]={-13,-13,-13,-13};
int npre[N]={}, ipre[N][CAP]={}, spre[N][CAP]={}, dpre[N][CAP]={};
int main(){
  for(int target=0;target<N;++target) for(int pre=0;pre<NE;++pre) for(int syn=0;syn<M;++syn)
    if(post[pre][syn]==target){int dd=0; while(dd<D){bool found=false;for(int q=0;q<dl[pre][dd];++q) if(delays[pre][dd][q]==syn) found=true; if(found)break; ++dd;}
      int k=npre[target]++; ipre[target][k]=pre; spre[target][k]=syn; dpre[target][k]=dd;}
  int ft[CAP]={-D}, fi[CAP]={0}, nf=1;
  std::cout<<std::setprecision(9);
  // Static configuration record: post, delay lengths, and presynaptic map triples.
  std::cout<<"S";for(auto &row:post)for(int x:row)std::cout<<','<<x;
  for(auto &row:dl)for(int x:row)std::cout<<','<<x;
  for(auto &neuron:delays)for(auto &age:neuron)for(int x:age)std::cout<<','<<x;
  for(float x:a)std::cout<<','<<x;for(float x:d)std::cout<<','<<x;
  for(auto &row:s)for(float x:row)std::cout<<','<<x;
  for(float x:v)std::cout<<','<<x;for(float x:u)std::cout<<','<<x;
  for(int target=0;target<N;++target)for(int j=0;j<npre[target];++j)
    std::cout<<','<<target<<','<<ipre[target][j]<<','<<dpre[target][j]<<','<<spre[target][j];
  std::cout<<'\n';
  for(int t=0;t<4;++t){
    float I[N]={}; int fired[N], nfire=0;
    for(int i=0;i<N;++i) if(v[i]>=30){fired[nfire++]=i;v[i]=-65;u[i]+=d[i];ltp[i][t+D]=.1f;ltd[i]=.12f;
      for(int j=0;j<npre[i];++j) sd[ipre[i][j]][spre[i][j]]+=ltp[ipre[i][j]][t+D-dpre[i][j]-1]; ft[nf]=t;fi[nf++]=i;}
    int k=nf; while(t-ft[--k]<D){int pre=fi[k], age=t-ft[k];for(int j=0;j<dl[pre][age];++j){int syn=delays[pre][age][j], target=post[pre][syn];I[target]+=s[pre][syn];if(pre<NE)sd[pre][syn]-=ltd[target];}}
    for(int i=0;i<N;++i){v[i]+=.5f*((.04f*v[i]+5)*v[i]+140-u[i]+I[i]);v[i]+=.5f*((.04f*v[i]+5)*v[i]+140-u[i]+I[i]);u[i]+=a[i]*(.2f*v[i]-u[i]);ltp[i][t+D+1]=.95f*ltp[i][t+D];ltd[i]*=.95f;}
    // One full-state record per timestep; vectors are comma-separated and ordered.
    std::cout<<"T,"<<t<<",F,"<<nfire;for(int j=0;j<nfire;++j)std::cout<<','<<fired[j];
    std::cout<<",I";for(float x:I)std::cout<<','<<x;
    std::cout<<",V";for(float x:v)std::cout<<','<<x;
    std::cout<<",U";for(float x:u)std::cout<<','<<x;
    std::cout<<",LTD";for(float x:ltd)std::cout<<','<<x;
    std::cout<<",SD";for(auto &row:sd)for(float x:row)std::cout<<','<<x;
    std::cout<<",SYN";for(auto &row:s)for(float x:row)std::cout<<','<<x;
    std::cout<<",LTP";for(auto &row:ltp)for(float x:row)std::cout<<','<<x;
    std::cout<<",BUF,"<<nf;for(int j=0;j<nf;++j)std::cout<<','<<ft[j]<<','<<fi[j];
    std::cout<<'\n';
  }
}
