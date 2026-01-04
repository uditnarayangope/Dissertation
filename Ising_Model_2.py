import numpy as np
import matplotlib.pyplot as plt 
import numba 
from numba import njit
from scipy.ndimage import convolve , generate_binary_structure
#===================Energy Function===============================
def get_energy(lattice):
    #Applies to nearest neighbour summation 
    kern = generate_binary_structure(2,1)
    kern[1][1]=False
    arr = -lattice*convolve(lattice,kern,mode='constant',cval=0)
    return arr.sum()
#=================Metropolis Algorithm===========================
@numba.njit("UniTuple(f8[:],2)(f8[:,:],i8,f8,f8)",nopython=True,nogil=True)
def metropolis(spin_arr,times,BJ,energy):
    N=50
    spin_arr = spin_arr.copy()
    net_spins = np.zeros(times-1)
    net_energy = np.zeros(times-1)
    for t in range(0,times-1):
        #2.pick random point in array and flip spin
        x = np.random.randint(0,N)
        y = np.random.randint(0,N)
        spin_i = spin_arr[x,y]#initial spin
        spin_f = spin_i*-1 #proposed spin flip

        #compute change in energy
        E_i = 0
        E_f = 0
        if x>0:
            E_i +=-spin_i*spin_arr[x-1,y]
            E_f +=-spin_f*spin_arr[x-1,y]
        if x<N-1:
            E_i = -spin_i*spin_arr[x+1,y]
            E_f = -spin_f*spin_arr[x+1,y]
        if y>0:
            E_i = -spin_i*spin_arr[x,y-1]
            E_f = -spin_f*spin_arr[x,y-1]
        if y<N-1:
            E_i = -spin_i*spin_arr[x,y+1]
            E_f = -spin_f*spin_arr[x,y+1]
        dE = E_f-E_i
        if (dE>0)*(np.random.random() < np.exp(-BJ*dE)):
            spin_arr[x,y]=spin_f
            energy +=dE
        elif dE<=0:
            spin_arr[x,y]=spin_f
            energy +=dE
        net_spins[t]=spin_arr.sum()
        net_energy[t]=energy
    return net_spins,net_energy

# 50 by 50 grid

N=50
init_random = np.random.random((N,N))
lattice_n=np.zeros((N,N))
lattice_n[init_random>=0.75]=1
lattice_n[init_random<=0.75]=-1
init_random = np.random.random((N,N))
lattice_p = np.zeros((N,N))
lattice_p[init_random>=0.25]=1
lattice_p[init_random<=0.25]=-1
print(init_random)
#plt.imshow(lattice_n)
#plt.show()
print(get_energy(lattice_p))
spins,energies =metropolis(lattice_n,1000000,0.2,get_energy(lattice_n))
fig ,axes = plt.subplots(1,2,figsize=(12,4))
ax = axes[0]
ax.plot(spins/N**2)
ax.set_xlabel("Algorithm Time Steps")
ax.set_ylabel(r"Average Spin $\bar{m}$")
ax.grid()
ax = axes[1]
ax.plot(energies)
ax.set_xlabel("Algorithm Time Steps")
ax.set_ylabel(r"Energy $E/J$")
ax.grid()
fig.tight_layout()
fig.suptitle(r"Evolution of Average Spin and Energy for $\beta J=$0.7",y=1.07,size=18)
print(energies)
plt.show()
