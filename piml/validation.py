import numpy as np
import matplotlib.pyplot as plt

alpha = np.loadtxt('parameter.csv', delimiter=',')

tf = 10
ti = 0.01
tspan = np.arange(0,tf,ti)
sample_size = len(tspan)

X1 = np.zeros((3,sample_size))
X2 = np.zeros((3,sample_size))

wr = 1
vr = 1
#A = np.array([[0, wr, 0],[-wr, 0, vr],[0, 0, 0]])

# sin파
# A1 = np.array([[0, 2, 0],[-2, 0, 2],[0, 0, 0]])
# A2 = np.array([[0, 1, 0],[-1, 0, 1],[0, 0, 0]])

# 복잡한 uncertainty
A1 = np.array([[0, 3, 0],[-3, 0, 3],[0, 0, 0]])
A2 = np.array([[0, 0.5, 0],[-0.5, 0, 0.5],[0, 0, 0]])

# X1[:,0] = np.array([10,-1,2])
# X2[:,0] = np.array([10,-1,2])

X1[:,0] = np.array([-5,10,5])
X2[:,0] = np.array([-5,10,5])

#X[:,0] = np.array([np.sqrt(2),0,0])

def plant(A, x):

    dx = A@x

    return dx

def rk(A,x,t):

    k1 = plant(A, x) * t
    k2 = plant(A, x + k1 * 0.5) * t
    k3 = plant(A, x + k2 * 0.5) * t
    k4 = plant(A, x + k3) * t
    dx = x + ((k1 + k4) / 6 + (k2 + k3) / 3)
    return dx


for i in range(sample_size-1):

    # A11 = np.array([[0, wr+(0.5 * np.sin(2*np.pi*(ti*i+2)/6+1)+0.5*np.cos(4*np.pi*(ti*i+2)/6)+1)*1/np.sqrt((ti*i+2)+1), 0],
    #                 [-wr-(0.5 * np.sin(2*np.pi*(ti*i+2)/6+1)+0.5*np.cos(4*np.pi*(ti*i+2)/6)+1)*1/np.sqrt((ti*i+2)+1), 0, vr + (0.5 * np.sin(2*np.pi*(ti*i+2)/6+1)+0.5*np.cos(4*np.pi*(ti*i+2)/6)+1)*1/np.sqrt((ti*i+2)+1)],
    #                 [0, 0, 0]])
    A11 = np.array([[0, 1 + (0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
        4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1), 0],
                     [-1 - (0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
                         4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1), 0, 1 + (
                                  0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
                              4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)],
                     [0, 0, 0]])

    A22 = alpha[i] * A1 + (1 - alpha[i]) * A2

    X1[:, i + 1] = rk(A11, X1[:, i], ti)
    X2[:, i + 1] = rk(A22, X2[:, i], ti)

plt.figure(1)
plt.plot(tspan,X1[0], label='True solution')
plt.plot(tspan,X1[1], label='True solution')
plt.plot(tspan,X1[2], label='True solution')

plt.plot(tspan,X2[0], label='Learned Dynamics', linestyle = ':')
plt.plot(tspan,X2[1], label='Learned Dynamics', linestyle = ':')
plt.plot(tspan,X2[2], label='Learned Dynamics', linestyle = ':')

plt.xlabel('Time')
plt.ylabel('State')
plt.title('Algorithm Validation')
plt.grid(True, which='both')
plt.legend()

plt.show()