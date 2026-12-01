#include <iostream>
#include <math.h>
#include <stdio.h>
#include <stdlib.h> 
#include <cstdio>

#define getrandom(max1) ((rand()%(int)((max1)))) // random integer between 0 and max-1


const int Ne = 800; 
const int Ni = 200; 

const int N = Ne + Ni; 
const int M = 100; 
const int D = 20; 
float sm = 10.0; 
int post[N][M]; 
float s[N][M] , sd[N][M]; 

short delays_length[N][D]; 
short delays[N][D][M]; 

int N_pre[N], I_pre[N][3*M], D_pre[N][3*M]; 

float *s_pre[N][3*M], *sd_pre[N][3*M]; 

float LTP[N][1001+D], LTD[N]; 

float a[N], d[N]; 
float v[N], u[N]; 
int N_firings; 

const int N_firings_max = 100*N; 
int firings[N_firings_max][2]; 

