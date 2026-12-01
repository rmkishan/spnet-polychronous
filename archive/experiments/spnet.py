#%% 
import numpy as np 
import matplotlib.pyplot as plt 

M = 100 # number of synapses per neuron 
D = 20 # maximal conduction delay 
Ne = 800 # excitaroy neurons 
Ni = 200 # inhibitory neurons 
N = Ne + Ni # total number of neurons 
sm = 10 

a = np.concatenate((0.02*np.ones(Ne), 0.1*np.ones(Ni))) 

d = np.concatenate((8*np.ones(Ne), 2*np.ones(Ni))) 

post = np.empty(shape = (N, M), dtype = int)

for i in range(N):
    # Generate all possible targets for this neuron
    if i < Ne:
        # Excitatory neuron can connect to any neuron
        possible_targets = np.arange(N)
    else:
        # Inhibitory neuron can only connect to excitatory neurons
        possible_targets = np.arange(Ne)
    
    # Remove self-connection
    possible_targets = possible_targets[possible_targets != i]
    
    # Sample M unique targets
    post[i, :] = np.random.choice(possible_targets, size=M, replace=False)



#%% 
s = np.concatenate((6*np.ones((Ne, M)),  -5*np.ones((Ni, M))))
sd = np.zeros((N, M))
delays = np.empty((N, D, M), dtype=int)
delays_length = np.zeros((N, D), dtype = int )

# delays_length[:Ne] = int(M/D) 
# delays[:Ne, :, :int(M/D)] = np.arange(int(M/D))

# delays_length[Ne:, 0] = M 
# delays[Ne:, 0] = np.arange(M)
for i in range(N):
    ind = 0 
    if i <Ne: 
        for j in range(D): 
            delays_length[i, j] = int(M/D) 
            for k in range(delays_length[i, j]):
                delays[i, j, k] = ind 
                ind+=1 
    else: 
        delays_length[i, 0] = M 
        delays[i, 0] = np.arange(M) 

#%% 
N_pre = np.empty(N, dtype = int )
I_pre = np.empty((N, 3*M), dtype = int)
D_pre = np.empty((N, 3*M), dtype = int)
s_pre = np.empty((N, 3*M, 2), dtype = int )
sd_pre = np.empty((N, 3*M, 2), dtype = int)




for i in range(N): 
    N_pre[i] = np.sum(np.where(post[:Ne])==i)

for i in range(N): 
    for j in range(Ne):
        for k in range(M):
            if post[j, k] == i: 
                I_pre[i, N_pre[i]] = j
        
                for dd in range(D): 
                    for jj in range(delays_length[j, dd]):
                        if post[j, delays[j, dd, jj]]==i: 
                            D_pre[i, N_pre[i]] = dd
                        
                s_pre[i, N_pre[i]] = [j, k]
                sd_pre[i, N_pre[i]] = [j, k] 
#%%
LTP = np.zeros((N, 1001+D)) 
LTD = np.zeros((N,))
v = -65*np.ones((N, )) 
u = 0.2*v.copy()
N_firings_max = 100*N 
firings = np.empty((N_firings_max, 2), dtype = int)
N_firings = 1
firings[0, 0] = -D 
firings[0, 1] = 0  

simulation_time = 60*60*24 

for sec in range(simulation_time): 
    for t in range(1000): 
        I = np.zeros((N, ))
        I[np.random.randint(0, N)] = 20.0  

        fired = np.where(v>=30.0)[0]
        v[fired] = -65.0 
        u[fired] += d[fired] 
        LTP[fired, t+D] = 0.1 
        LTD[fired] = 0.12 

        sd[sd_pre[fired, :len(N_pre[fired])]] += LTP[I_pre[fired, :len(N_pre[fired])], t+D-D_pre[fired, :len(N_pre[fired])] - 1]

        # for i in fired:
        #     for j in range(N_pre[i]):
        #         j_idx, k_idx = sd_pre[i, j]
        #         pre_i = I_pre[i, j]
        #         delay = D_pre[i, j]
        #         sd[j_idx, k_idx] += LTP[pre_i, t + D - delay - 1]

        
        firings[N_firings:N_firings + len(fired), 0] = t 
        firings[N_firings:N_firings + len(fired), 1] = fired 
        N_firings += len(fired) 
        if (N_firings == N_firings_max):
            print(f"Two many spikes at t = {t}, ignoring all ")
            N_firings = 1
        k = N_firings 
        while (t-firings[k-1, 0] < D):
            k = k-1  
            delay_offset = t-firings[k, 0]
            pre_neuron = firings[k, 1]
            i = post[pre_neuron,delays[pre_neuron, delay_offset, :delays_length[pre_neuron, delay_offset]]] 
            I[i] += s[pre_neuron, delays[pre_neuron, delay_offset, :delays_length[pre_neuron, delay_offset]]]
            if pre_neuron < Ne: 
                sd[pre_neuron, delays[pre_neuron, delay_offset, :delays_length[pre_neuron, delay_offset]]] -= LTD[:delays_length[pre_neuron, delay_offset]]
            # for j in range(delays_length[pre_neuron, delay_offset]): 
            #     i = post[pre_neuron, delays[pre_neuron, delay_offset, j]]
            #     I[i] += s[pre_neuron, delays[pre_neuron, delay_offset, j]]
            #     if pre_neuron < Ne : 
            #         sd[pre_neuron, delays[pre_neuron, delay_offset, j]] -= LTD[i]
        v += 0.5*((0.04*v+5)*v+140-u + I)
        v += 0.5*((0.04*v+5)*v+140-u + I)
        u += a*(0.2*v-u) 
        LTP[:, t+D+1] =0.95*LTP[:, t+D]
        LTD *= 0.95 

    show_plot = False 
    print(f"sec {sec}, firing rate = {N_firings/N}")
    if show_plot: 
        plt.plot(firings[:, 0], firings[:, 1], '.', markersize = 1.0)
        plt.show()
    LTP[:, :D+1] = LTP[:, 1000:]
    k=N_firings -1 
    while (1000-firings[k, 0] < D): 
        k = k-1 
    # for i in range(1, N_firings-k): 
    #     firings[i, 0] = firings[k+i, 0]-1000 
    #     firings[i, 1] = firings[k+i, 1]
    firings[1:N_firings-k, 0] = firings[k+1:N_firings, 0]-1000 
    firings[1:N_firings-k, 1] = firings[k+1:N_firings, 1] 

    N_firings = N_firings - k 

    s[:Ne, :] +=0.01+sd[:Ne, :]
    sd[:Ne, :] *= 0.9 
    s[:Ne] = np.clip(s[:Ne], 0.0, sm)

# CHatGPT implementation 
# for sec in range(simulation_time):
#     for t in range(1000):
#         I = np.zeros(N)
#         for _ in range(N // 1000):
#             I[np.random.randint(0, N)] = 20.0

#         fired = np.where(v >= 30.0)[0]
#         v[fired] = -65.0
#         u[fired] += d[fired]
#         LTP[fired, t + D] = 0.1
#         LTD[fired] = 0.12

#         for i in fired:
#             for j in range(N_pre[i]):
#                 j_idx, k_idx = sd_pre[i, j]
#                 pre_i = I_pre[i, j]
#                 delay = D_pre[i, j]
#                 sd[j_idx, k_idx] += LTP[pre_i, t + D - delay - 1]

#         firings[N_firings:N_firings + len(fired), 0] = t
#         firings[N_firings:N_firings + len(fired), 1] = fired
#         N_firings += len(fired)

#         if N_firings >= N_firings_max:
#             print(f"Too many spikes at t={t}, resetting firings")
#             N_firings = 1

#         k = N_firings
#         while (t - firings[k - 1, 0] < D):
#             k -= 1
#             delay_offset = t - firings[k, 0]
#             pre_neuron = firings[k, 1]
#             for j in range(delays_length[pre_neuron, delay_offset]):
#                 i = post[pre_neuron, delays[pre_neuron, delay_offset, j]]
#                 I[i] += s[pre_neuron, delays[pre_neuron, delay_offset, j]]
#                 if pre_neuron < Ne:
#                     sd[pre_neuron, delays[pre_neuron, delay_offset, j]] -= LTD[i]

#         v += 0.5 * ((0.04 * v + 5) * v + 140 - u + I)
#         v += 0.5 * ((0.04 * v + 5) * v + 140 - u + I)
#         u += a * (0.2 * v - u)
#         LTP[:, t + D + 1] = 0.95 * LTP[:, t + D]
#         LTD *= 0.95

#     print(f"sec={sec}, firing rate={N_firings / N:.2f}")

#     # Shift spike buffer
#     LTP[:, :D + 1] = LTP[:, 1000:]
#     k = N_firings - 1
#     while (1000 - firings[k, 0] < D):
#         k -= 1
#     for i in range(1, N_firings - k):
#         firings[i, 0] = firings[k + i, 0] - 1000
#         firings[i, 1] = firings[k + i, 1]
#     N_firings -= k

#     # Update weights
#     s[:Ne] += 0.01 + sd[:Ne]
#     sd[:Ne] *= 0.9
#     s[:Ne] = np.clip(s[:Ne], 0.0, sm)





#%% 
