import numpy as np

x = np.arange(0,10,0.1)

y1 = np.sin(x)+1
y2 = 2 * x ** 2 + 3 * x - 1
y3 = np.exp(2 * x + 1)
y4 = (x+1)/(x+2)

import matplotlib.pyplot as plt
fig , ax = plt.subplots(2,2, figsize=(20,10))
ax[0,0].set_title("Funkcja sinus")
ax[0,0].plot(x, y1 , label='y1(x)',color="blue")
ax[0,0].set_xlabel("x")
ax[0,0].set_ylabel("y")
ax[1,0].set_title("Funkcja kwadratowa")
ax[1,0].plot(x,y2,label='y2(x)',color="red")
ax[1,0].set_xlabel("x")
ax[1,0].set_ylabel("y")
ax[0,1].set_title("Funkcja e")
ax[0,1].plot(x,y3,label='y3(x)',color="black")
ax[0,1].set_xlabel("x")
ax[0,1].set_ylabel("y")
ax[0,1].set_yscale('log')
ax[1,1].set_title("Funkcja homograficzna")
ax[1,1].plot(x,y4,label='y4(x)',color="green")
ax[1,1].set_xlabel("x")
ax[1,1].set_ylabel("y")

for a in ax.flat:
    a.grid(True)
    a.legend()
plt.tight_layout()
plt.show()
