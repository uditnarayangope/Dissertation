#simulaton of ising model using chat gpt
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

#parameters
N=50
J=1.0
T=3.5

MC_STEPS=N*N
FRAMES = 300

#Initialize lattice
lattice = np.random.choice([-1,1],size=(N,N))

#Energy change function
def delta_energy(lattice,i,j):
    spin=lattice[i,j]
    neighbours = (lattice[(i+1)%N,j]+lattice[(i-1)%N,j]+lattice[(i,(j+1)%N)]+lattice[i,(j-1)%N])
    return 2*J*spin*neighbours

#Monte Carlo Method
def monte_carlo_step(lattice):
    for _ in range(MC_STEPS):
        i=np.random.randint(0,N)
        j=np.random.randint(0,N)
        dE = delta_energy(lattice , i , j)
        if dE <=0 or np.random.rand() < np.exp(-dE / T):
            lattice[i,j]*=-1

#Animation setup
fig , ax = plt.subplots()
img = ax.imshow(lattice , cmap ='coolwarm',vmin=-1,vmax=1)
ax.set_title(f"2D Ising Model Simulation (T={T})")
ax.axis('off')

#Update Function
def update(frame):
    monte_carlo_step(lattice)
    img.set_data(lattice)
    return [img]

#Run Animation
ani = FuncAnimation(fig,update,frames=FRAMES,interval=50)
ani.save("ising_model_3_5.gif",writer="pillow",fps=20)
plt.show()
