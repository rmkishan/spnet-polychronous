from python import Python 


def main(): 
    np = Python.import_module("numpy") 
    plt = Python.import_module("matplotlib.pyplot") 


    alias M = 100 # number of synapses per neuron 
    alias D = 20 # maximal conduction delay 
    alias Ne = 800 # excitatory neurons 
    alias Ni = 200 # inhibitory neurons 
    alias N = Ne + Ni # total number of neurons 
    alias sm = 10 

    a = np.concatenate((0.02*np.ones(Ne), 0.1*np.ones(Ni))) 
    d = np.concatenate((8*np.ones(Ne), 2*np.ones(Ni))) 

    # Optimized connection matrix generation
    post = np.empty((N, M), dtype=int)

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

    # Vectorized synaptic strength initialization
    s = np.concatenate((6*np.ones((Ne, M)), -5*np.ones((Ni, M))))
    sd = np.zeros((N, M))

    # Optimized delay structure initialization
    delays = np.empty((N, D, M), dtype=int)
    delays_length = np.zeros((N, D), dtype=int)

    # Vectorized delay initialization for excitatory neurons
    delays_length[:Ne, :] = M // D
    excitatory_delays = np.tile(np.arange(M), (Ne, 1)).reshape(Ne, D, M//D)
    delays[:Ne, :, :M//D] = excitatory_delays

    # Vectorized delay initialization for inhibitory neurons
    delays_length[Ne:, 0] = M
    delays[Ne:, 0, :M] = np.tile(np.arange(M), (Ni, 1))

    # Optimized presynaptic connection mapping
    N_pre = np.zeros(N, dtype=int)
    I_pre = np.empty((N, 3*M), dtype=int)
    D_pre = np.empty((N, 3*M), dtype=int)
    s_pre = np.empty((N, 3*M, 2), dtype=int)
    sd_pre = np.empty((N, 3*M, 2), dtype=int)

    # Vectorized approach for building presynaptic connections
    for target in range(N):
        # Find all presynaptic connections to this target
        pre_neurons, synapse_indices = np.where(post[:Ne] == target)
        n_connections = len(pre_neurons)
        
        N_pre[target] = n_connections
        if n_connections > 0:
            I_pre[target, :n_connections] = pre_neurons
            
            # Vectorized delay calculation
            delay_indices = synapse_indices // (M // D)
            delay_indices = np.clip(delay_indices, 0, D-1)
            D_pre[target, :n_connections] = delay_indices
            
            # Store synapse information
            s_pre[target, :n_connections, 0] = pre_neurons
            s_pre[target, :n_connections, 1] = synapse_indices
            sd_pre[target, :n_connections, 0] = pre_neurons
            sd_pre[target, :n_connections, 1] = synapse_indices

    # Initialize simulation variables
    LTP = np.zeros((N, 1001+D)) 
    LTD = np.zeros(N)
    v = -65*np.ones(N) 
    u = 0.2*v.copy()
    N_firings_max = 100*N 
    firings = np.empty((N_firings_max, 2), dtype=int)
    N_firings = 1
    firings[0, 0] = -D 
    firings[0, 1] = 0  

    simulation_time = 60*60*24 

    for sec in range(simulation_time): 
        for t in range(1000): 
            # random input
            I = np.zeros(N)
            I[np.random.randint(0, N)] = 20.0  

            # Find fired neurons
            fired = np.where(v >= 30.0)[0]
            
            if len(fired) > 0:
                #  reset of fired neurons
                v[fired] = -65.0 
                u[fired] += d[fired] 
                LTP[fired, t+D] = 0.1 
                LTD[fired] = 0.12 

                # STDP updates
                for neuron in fired:
                    n_pre = N_pre[neuron]
                    if n_pre > 0:
                        pre_indices = I_pre[neuron, :n_pre]
                        delays_pre = D_pre[neuron, :n_pre]
                        synapse_coords = sd_pre[neuron, :n_pre]
                        
                        # update
                        ltp_values = LTP[pre_indices, t + D - delays_pre - 1]
                        sd[synapse_coords[:, 0], synapse_coords[:, 1]] += ltp_values

            # Record firings
            n_fired = len(fired)
            if n_fired > 0:
                if N_firings + n_fired >= N_firings_max:
                    print(f"Too many spikes at t = {t}, resetting firings")
                    N_firings = 1
                else:
                    firings[N_firings:N_firings + n_fired, 0] = t 
                    firings[N_firings:N_firings + n_fired, 1] = fired 
                    N_firings += n_fired

            # Process delayed spikes -  where possible
            k = N_firings - 1
            while k > 0 and (t - firings[k, 0] < D):
                delay_offset = t - firings[k, 0]
                pre_neuron = firings[k, 1]
                
                if delay_offset >= 0 and delay_offset < D:
                    n_connections = delays_length[pre_neuron, delay_offset]
                    if n_connections > 0:
                        # synaptic input
                        target_indices = post[pre_neuron, delays[pre_neuron, delay_offset, :n_connections]]
                        synaptic_weights = s[pre_neuron, delays[pre_neuron, delay_offset, :n_connections]]
                        
                        # Use np.add.at for efficient accumulation
                        np.add.at(I, target_indices, synaptic_weights)
                        
                        # LTD update for excitatory neurons
                        if pre_neuron < Ne:
                            synapse_indices = delays[pre_neuron, delay_offset, :n_connections]
                            ltd_values = LTD[target_indices]
                            sd[pre_neuron, synapse_indices] -= ltd_values
                k -= 1

            # membrane potential update (Izhikevich model)
            dv = 0.5 * ((0.04 * v + 5) * v + 140 - u + I)
            v += dv
            v += 0.5 * ((0.04 * v + 5) * v + 140 - u + I)
            u += a * (0.2 * v - u)
            
            # LTP and LTD decay
            LTP[:, t+D+1] = 0.95 * LTP[:, t+D]
            LTD *= 0.95 

        # Progress reporting
        print(f"sec {sec}, firing rate = {N_firings/N:.2f}")
        
        # plt.plot(firings[:, 0], firings[:, 1], '.', markersize = 1)
        # plt.show()
        # Vectorized buffer management
        LTP[:, :D+1] = LTP[:, 1000:]
        
        # Find cutoff point for spike buffer
        k = N_firings - 1 
        while k > 0 and (1000 - firings[k, 0] < D): 
            k -= 1 
        
        #  spike buffer update
        if N_firings - k > 1:
            n_keep = N_firings - k - 1
            firings[1:n_keep+1, 0] = firings[k+1:N_firings, 0] - 1000 
            firings[1:n_keep+1, 1] = firings[k+1:N_firings, 1] 
            N_firings = n_keep + 1
        else:
            N_firings = 1

        # weight updates
        s[:Ne] += 0.01 + sd[:Ne]
        sd[:Ne] *= 0.9 
        s[:Ne] = np.clip(s[:Ne], 0.0, sm)

