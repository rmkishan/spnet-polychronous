// SPNET: Spiking neural network with axonal conduction delays and STDP
// Created by Eugene M. Izhikevich, Updated for modern C++ by ChatGPT
#include <iostream>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#define getrandom(max1) ((rand() % (int)((max1)))) // random integer between 0 and max-1

const int Ne = 800;         // excitatory neurons
const int Ni = 200;         // inhibitory neurons
const int N  = Ne + Ni;     // total number of neurons
const int M  = 100;         // number of synapses per neuron 
const int D  = 20;          // max axonal conduction delay
float sm = 10.0;            // max synaptic strength

int post[N][M];
float s[N][M], sd[N][M];
short delays_length[N][D];
short delays[N][D][M];
int N_pre[N], I_pre[N][3 * M], D_pre[N][3 * M];
float* s_pre[N][3 * M], *sd_pre[N][3 * M];
float LTP[N][1001 + D], LTD[N];
float a[N], d[N];
float v[N], u[N];
int N_firings;
const int N_firings_max = 100 * N;
int firings[N_firings_max][2];

void initialize()
{
    int i, j, k, jj, dd, exists, r;
    for (i = 0; i < Ne; i++) a[i] = 0.02; // RS
    for (i = Ne; i < N; i++) a[i] = 0.1;  // FS

    for (i = 0; i < Ne; i++) d[i] = 8.0;
    for (i = Ne; i < N; i++) d[i] = 2.0;

    for (i = 0; i < N; i++) for (j = 0; j < M; j++)
    {
        do {
            exists = 0;
            r = (i < Ne) ? getrandom(N) : getrandom(Ne);
            if (r == i) exists = 1;
            for (k = 0; k < j; k++)
                if (post[i][k] == r) exists = 1;
        } while (exists == 1);
        post[i][j] = r;
    }

    for (i = 0; i < Ne; i++) for (j = 0; j < M; j++) s[i][j] = 6.0;
    for (i = Ne; i < N; i++) for (j = 0; j < M; j++) s[i][j] = -5.0;
    for (i = 0; i < N; i++) for (j = 0; j < M; j++) sd[i][j] = 0.0;

    for (i = 0; i < N; i++)
    {
        short ind = 0;
        if (i < Ne)
        {
            for (j = 0; j < D; j++)
            {
                delays_length[i][j] = M / D;
                for (k = 0; k < delays_length[i][j]; k++)
                    delays[i][j][k] = ind++;
            }
        }
        else
        {
            for (j = 0; j < D; j++) delays_length[i][j] = 0;
            delays_length[i][0] = M;
            for (k = 0; k < M; k++) delays[i][0][k] = ind++;
        }
    }

    for (i = 0; i < N; i++)
    {
        N_pre[i] = 0;
        for (j = 0; j < Ne; j++)
        {
            for (k = 0; k < M; k++)
            {
                if (post[j][k] == i)
                {
                    I_pre[i][N_pre[i]] = j;
                    for (dd = 0; dd < D; dd++)
                    {
                        for (jj = 0; jj < delays_length[j][dd]; jj++)
                        {
                            if (post[j][delays[j][dd][jj]] == i)
                                D_pre[i][N_pre[i]] = dd;
                        }
                    }
                    s_pre[i][N_pre[i]] = &s[j][k];
                    sd_pre[i][N_pre[i]++] = &sd[j][k];
                }
            }
        }
    }

    for (i = 0; i < N; i++) for (j = 0; j < 1 + D; j++) LTP[i][j] = 0.0;
    for (i = 0; i < N; i++) LTD[i] = 0.0;
    for (i = 0; i < N; i++) v[i] = -65.0;
    for (i = 0; i < N; i++) u[i] = 0.2 * v[i];

    N_firings = 1;
    firings[0][0] = -D;
    firings[0][1] = 0;
}

int main()
{
    srand(time(0)); // seed the RNG
    int i, j, k, sec, t;
    float I[N];
    FILE* fs;

    initialize();

    for (sec = 0; sec < 60 * 60 * 24; sec++) // simulate 1 day
    {
        for (t = 0; t < 1000; t++) // simulate 1 sec
        {
            for (i = 0; i < N; i++) I[i] = 0.0;
            for (k = 0; k < N / 1000; k++)
                I[getrandom(N)] = 20.0;

            for (i = 0; i < N; i++)
            {
                if (v[i] >= 30)
                {
                    v[i] = -65.0;
                    u[i] += d[i];
                    LTP[i][t + D] = 0.1;
                    LTD[i] = 0.12;
                    for (j = 0; j < N_pre[i]; j++)
                        *sd_pre[i][j] += LTP[I_pre[i][j]][t + D - D_pre[i][j] - 1];

                    firings[N_firings][0] = t;
                    firings[N_firings++][1] = i;
                    if (N_firings == N_firings_max)
                    {
                        std::cout << "Too many spikes at t=" << t << " (ignoring all)\n";
                        N_firings = 1;
                    }
                }
            }

            k = N_firings;
            while (t - firings[--k][0] < D)
            {
                for (j = 0; j < delays_length[firings[k][1]][t - firings[k][0]]; j++)
                {
                    i = post[firings[k][1]][delays[firings[k][1]][t - firings[k][0]][j]];
                    I[i] += s[firings[k][1]][delays[firings[k][1]][t - firings[k][0]][j]];
                    if (firings[k][1] < Ne)
                        sd[firings[k][1]][delays[firings[k][1]][t - firings[k][0]][j]] -= LTD[i];
                }
            }

            for (i = 0; i < N; i++)
            {
                v[i] += 0.5 * ((0.04 * v[i] + 5) * v[i] + 140 - u[i] + I[i]);
                v[i] += 0.5 * ((0.04 * v[i] + 5) * v[i] + 140 - u[i] + I[i]);
                u[i] += a[i] * (0.2 * v[i] - u[i]);
                LTP[i][t + D + 1] = 0.95f * LTP[i][t + D];
                LTD[i] *= 0.95f;
            }
        }

        std::cout << "sec=" << sec << ", firing rate=" << float(N_firings) / N << "\n";

        fs = fopen("spikes.dat", "w");
        for (i = 1; i < N_firings; i++)
            if (firings[i][0] >= 0)
                fprintf(fs, "%d  %d\n", firings[i][0], firings[i][1]);
        fclose(fs);

        for (i = 0; i < N; i++)
            for (j = 0; j < D + 1; j++)
                LTP[i][j] = LTP[i][1000 + j];

        k = N_firings - 1;
        while (1000 - firings[k][0] < D) k--;
        for (i = 1; i < N_firings - k; i++)
        {
            firings[i][0] = firings[k + i][0] - 1000;
            firings[i][1] = firings[k + i][1];
        }
        N_firings -= k;

        for (i = 0; i < Ne; i++)
            for (j = 0; j < M; j++)
            {
                s[i][j] += 0.01f + sd[i][j];
                sd[i][j] *= 0.9f;
                if (s[i][j] > sm) s[i][j] = sm;
                if (s[i][j] < 0)  s[i][j] = 0.0f;
            }
    }

    return 0;
}
