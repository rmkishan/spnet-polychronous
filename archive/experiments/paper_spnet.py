#%% 
import numpy as np 
import matplotlib.pyplot as plt 
M = 100 # number of synapses per neuron 
D = 20 # maximal conduction delay 
Ne = 800 # excitaroy neurons 
Ni = 200 # inhibitory neurons 
N = Ne + Ni # total number of neurons 
sm = 10 

post = np.concatenate([np.random.randint(0, N, size = (Ne, M)), np.random.randint(0, Ne, size = (Ni, M))])

# Take care not to have multiple connections between neurons 

delays = [[[] for _ in range(D)] for _ in range(N)]
pre = [[] for _ in range(N)] 
aux = [[] for _ in range(N)] 


# The idea of synaptic weights is that each syanpse which a neuron is connected is not equally strong, some syanpses are more strong than others, a synaptic weight is a concept which implements this abstraction and is denoted by a number 

s = np.concatenate([6*np.ones((Ne, M)), -5*np.ones((Ni, M))]) # synaptic weights 
sd = np.zeros((N, M))  # and their derivates  

for i in range(N):
    if i<Ne: 
        for j in range(D):
            delays[i][j] = (M/D)*j + np.arange(int(M/D))
    else:
        delays[i][0] = np.arange(M)
    pre[i] = np.where(post == i & (s>0))[0]
    # aux implementation 
    aux[i] = N*(D-np.ceil(np.ceil(pre[i]/N)/(M/D))) + 1 + (pre[i]-1%N)

STDP = np.zeros((N, 1001+D)) # THe 1000 indicates ms ie 1000ms = 1s 
# Interesting, I can imagine how a syanpse of can fire at 999th ms of the first second and this is probably encoding for each second what will be the state of synapse when it will fire , for neuron , I think it records the time at which it will spike 


v = -65*np.ones(N)
u = -0.2*v.copy() 
a = np.concatenate([0.02*np.ones(Ne), np.ones(Ni)*0.1]) 
d = np.concatenate([8*np.ones(Ne), 2*np.ones(Ni)]) #neural dynamics parameter from the izhiciheizh dynamics, for updating v and u which is based on v and u system has four parameters a, b, c, d and I is the injection current 
# The above is for initalizing the v and u values for izhicheivk neuron and stdp is I dk why we defined as so 

simulation_range = 100

firings = [-D, 0] 
# I don;t know what the above does ? 


for sec in range(simulation_range):
    for t in range(1000):
        I = np.zeros(N) 
        I[np.random.randint(0, N)] = 20 #random thalamic input 
        fired = np.where(v>=30.0)[0] 
        v[fired] = -65.0     
        u[fired] = u[fired] + d[fired] 
        STDP[fired, t+D] = 0.1 
        for idx in fired:
            sd.flat[pre[idx]] = sd.flat[pre[idx]] + STDP.flat[N*t+aux[idx].astype(int)] 
        firings = np.vstack((firings, np.column_stack((t*np.ones(len(fired)), fired)))).astype(int)
        k = len(firings) - 1 

        # delta is a bad name 
        while firings[k, 0] > t-D : 
            delta = np.array(delays[firings[k, 1]][t-firings[k, 0]] , dtype=int) 
            ind = post[firings[k, 1],  delta] 
            I[ind] = I[ind] + s[firings[k, 1], delta] 
            sd[firings[k, 1], delta] = sd[firings[k, 1], delta] - 1.2*STDP[ind, t+D] 
            k = k-1 
        v = v + 0.5*((0.04*v+5)*v + 140 - u + I ) 
        v = v + 0.5*((0.04*v+5)*v + 140 - u + I ) 
        u = u + a*(0.2*v- u) 
        STDP[:, t+D] = 0.95*STDP[:, t+D] 
    
    print(f"sec : {sec} , Firing rate : {len(firings)/N}") 
    plt.plot(firings[:, 0], firings[:, 1], '.', markersize = 1 )
    plt.show()
    STDP[:, :D] = STDP[:, 1001:1001+D] 
    ind = np.where(firings[:, 0]>1001-D)[0]
    firings = np.vstack(([-D, 0], np.column_stack((firings[ind, 0]-1000, firings[ind, 1]))))
    s[:Ne, :] = np.maximum(0, np.minimum(sm, (0.01 + s[:Ne, :] + sd[:Ne, :])))
    sd = 0.9*sd
# %% 

