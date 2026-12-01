#include <cuda_runtime.h>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
namespace fs = std::filesystem;
#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){std::cerr<<cudaGetErrorString(e)<<"\n"; std::exit(1);} } while(0)

__device__ int clampi(int v,int lo,int hi){return max(lo,min(hi,v));}
__device__ int idx(int x,int y,int w){return (y*w+x)*3;}

__global__ void grayKernel(const unsigned char* in,unsigned char* out,int w,int h){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=w||y>=h)return; int p=idx(x,y,w);
 unsigned char g=(unsigned char)(0.299f*in[p]+0.587f*in[p+1]+0.114f*in[p+2]);
 out[p]=out[p+1]=out[p+2]=g;
}
__global__ void blurKernel(const unsigned char* in,unsigned char* out,int w,int h){
 const int k[3][3]={{1,2,1},{2,4,2},{1,2,1}};
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=w||y>=h)return;
 for(int c=0;c<3;c++){int sum=0;
  for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
   int xx=clampi(x+dx,0,w-1),yy=clampi(y+dy,0,h-1);
   sum+=in[idx(xx,yy,w)+c]*k[dy+1][dx+1];
  } out[idx(x,y,w)+c]=(unsigned char)(sum/16);
 }
}
__device__ int grayAt(const unsigned char* in,int x,int y,int w){
 int p=idx(x,y,w); return (int)(0.299f*in[p]+0.587f*in[p+1]+0.114f*in[p+2]);
}
__global__ void sobelKernel(const unsigned char* in,unsigned char* out,int w,int h){
 const int sx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
 const int sy[3][3]={{-1,-2,-1},{0,0,0},{1,2,1}};
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=w||y>=h)return; int gx=0,gy=0;
 for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
  int xx=clampi(x+dx,0,w-1),yy=clampi(y+dy,0,h-1),g=grayAt(in,xx,yy,w);
  gx+=g*sx[dy+1][dx+1]; gy+=g*sy[dy+1][dx+1];
 }
 unsigned char e=(unsigned char)min(255,(int)sqrtf((float)(gx*gx+gy*gy)));
 int p=idx(x,y,w); out[p]=out[p+1]=out[p+2]=e;
}
void process(const fs::path& file,const fs::path& outdir,const std::string& op){
 int w=0,h=0,ch=0; unsigned char* host=stbi_load(file.string().c_str(),&w,&h,&ch,3);
 if(!host){std::cerr<<"Skip unreadable: "<<file<<"\n";return;}
 size_t n=(size_t)w*h*3; unsigned char *di=nullptr,*dout=nullptr;
 CHECK(cudaMalloc(&di,n)); CHECK(cudaMalloc(&dout,n));
 CHECK(cudaMemcpy(di,host,n,cudaMemcpyHostToDevice));
 dim3 block(16,16),grid((w+15)/16,(h+15)/16);
 if(op=="grayscale")grayKernel<<<grid,block>>>(di,dout,w,h);
 else if(op=="blur")blurKernel<<<grid,block>>>(di,dout,w,h);
 else sobelKernel<<<grid,block>>>(di,dout,w,h);
 CHECK(cudaGetLastError()); CHECK(cudaDeviceSynchronize());
 std::vector<unsigned char> result(n); CHECK(cudaMemcpy(result.data(),dout,n,cudaMemcpyDeviceToHost));
 fs::create_directories(outdir); fs::path out=outdir/(file.stem().string()+".png");
 if(stbi_write_png(out.string().c_str(),w,h,3,result.data(),w*3))
  std::cout<<op<<": "<<file.filename()<<" -> "<<out<<"\n";
 CHECK(cudaFree(di)); CHECK(cudaFree(dout)); stbi_image_free(host);
}
bool supported(fs::path p){
 std::string e=p.extension().string(); std::transform(e.begin(),e.end(),e.begin(),[](unsigned char c){return (char)std::tolower(c);});
 return e==".png"||e==".jpg"||e==".jpeg"||e==".bmp"||e==".tga";
}
int main(int argc,char**argv){
 fs::path input,output="results"; std::string op="all";
 for(int i=1;i<argc;i++){std::string a=argv[i];
  if(a=="--input"&&i+1<argc)input=argv[++i];
  else if(a=="--output"&&i+1<argc)output=argv[++i];
  else if(a=="--operation"&&i+1<argc)op=argv[++i];
  else {std::cerr<<"Usage: "<<argv[0]<<" --input DIR [--output DIR] [--operation all|grayscale|blur|sobel]\n";return 1;}
 }
 if(!fs::is_directory(input)||(op!="all"&&op!="grayscale"&&op!="blur"&&op!="sobel")){std::cerr<<"Invalid input directory or operation\n";return 1;}
 int devices=0; CHECK(cudaGetDeviceCount(&devices)); if(!devices){std::cerr<<"No CUDA GPU\n";return 1;}
 cudaDeviceProp prop{}; CHECK(cudaGetDeviceProperties(&prop,0)); std::cout<<"GPU: "<<prop.name<<"\n";
 int count=0;
 for(const auto& e:fs::directory_iterator(input))if(e.is_regular_file()&&supported(e.path())){
  if(op=="all"){process(e.path(),output/"grayscale","grayscale");process(e.path(),output/"blur","blur");process(e.path(),output/"sobel","sobel");}
  else process(e.path(),output/op,op);
  count++;
 }
 std::cout<<"Input files attempted: "<<count<<"\nDone.\n"; return 0;
}
