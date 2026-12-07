import numpy as np
import matplotlib.pyplot as plt
import math


wr = 0.5
vr = 0.5

# A1 = np.array([[0, wr+0.4, 0],[-(wr+0.4), 0, vr+0.4],[0, 0, 0]])
# A2 = np.array([[0, wr-0.4, 0],[-(wr-0.4), 0, vr-0.4],[0, 0, 0]])
A1 = np.array([[0, 1, 0],[-1, 0, 3],[0, 0, 0]])
A2 = np.array([[0, 1, 0],[-1, 0, 0.5],[0, 0, 0]])
B = np.array([[-1, 0],[0, 0],[0, -1]])

#  업데이트된 제어 입력 (5/18)
K_constant = np.array([[0.9106,-0.2211,-0.0829],[-0.3281,0.5162,0.9646]]) # Best Solution

# K_constant = np.array([[0.8875,0.2345,0.0729],[-0.5395,1.2196,0.7232]])

#  업데이트된 제어 입력 (5/18)

K1 = np.array([[0.9733,0.1368,0.1110],[-0.8583,1.3540,0.8570]]) # Best Solution
K2 = np.array([[0.7778,-0.1246,0.0085],[-0.0992,0.2957,0.5439]]) # Best Solution

# K1 = np.array([[1.0180,0.0579,0.0267],[-1.1787,3.1423,0.7742]])
# K2 = np.array([[1.0003,0.1104,0.0314],[-0.3259,0.6062,0.5466]])

alpha = np.loadtxt('parameter.csv', delimiter=',')


def plant(A, x, U):

    dx = A@x+B@U

    return dx

def rk(A,x,t,U):


    k1 = plant(A, x, U) * t
    k2 = plant(A, x + k1 * 0.5, U) * t
    k3 = plant(A, x + k2 * 0.5, U) * t
    k4 = plant(A, x + k3, U) * t
    dx = x + ((k1 + k4) / 6 + (k2 + k3) / 3)
    return dx

# Plot the state
# x = []
# y = []
# theta_l = []

# for theta in range(270,991):
#     x.append(2 + np.sqrt(9)*math.cos(math.radians(theta)))
#     y.append(2 + np.sqrt(9)*math.sin(math.radians(theta)))
#     theta_l.append((math.radians(theta)+math.pi/2)%(2*math.pi))

x = [2,]
y = [0,]
theta_l = [0,]

v = 2*math.pi
w = 1*math.pi

for i in range(1,1001):
    dx1 = v*math.cos(theta_l[i-1])
    dx2 = v*math.sin(theta_l[i-1])
    dx3 = w

    # Discrete에서 더하기하면 적분 개념 이용
    x.append(x[i-1] + 1/100*dx1)
    y.append(y[i-1] + 1/100*dx2)
    theta_l.append(theta_l[i-1] + 1/100*dx3)


x_follow1 = []
y_follow1 = []
theta_follow1 = []

x_follow1.append(2)
y_follow1.append(2)
theta_follow1.append(0)

x_follow2 = []
y_follow2 = []
theta_follow2 = []

x_follow2.append(2)
y_follow2.append(2)
theta_follow2.append(0)

x_e1 = []
y_e1 = []
theta_e1 = []

x_e1.append(x[0]-x_follow1[0])
y_e1.append(y[0]-y_follow1[0])
theta_e1.append(theta_l[0]-theta_follow1[0])

# x_e1.append((x[0]-x_follow1[0])*(math.cos(theta_follow1[0]))+(y[0]-y_follow1[0])*(math.sin(theta_follow1[0])))
# y_e1.append((x[0]-x_follow1[0])*(-math.sin(theta_follow1[0]))+(y[0]-y_follow1[0])*(math.cos(theta_follow1[0])))
# theta_e1.append(theta_l[0]-theta_follow1[0])

x_e2 = []
y_e2 = []
theta_e2 = []

x_e2.append(x[0]-x_follow2[0])
y_e2.append(y[0]-y_follow2[0])
theta_e2.append(theta_l[0]-theta_follow2[0])

# x_e2.append((x[0]-x_follow2[0])*(math.cos(theta_follow2[0]))+(y[0]-y_follow2[0])*(math.sin(theta_follow2[0])))
# y_e2.append((x[0]-x_follow2[0])*(-math.sin(theta_follow2[0]))+(y[0]-y_follow2[0])*(math.cos(theta_follow2[0])))
# theta_e2.append(theta_l[0]-theta_follow2[0])

for i in range(0,1000):

    X1 = np.array([x_e1[i], y_e1[i], theta_e1[i]]).reshape(-1, 1)
    X2 = np.array([x_e2[i], y_e2[i], theta_e2[i]]).reshape(-1, 1)

    K = alpha[i]*K1+(1-alpha[i])*K2

    # U1 = K_constant @ X1
    # U2 = K @ X2
    # A11 = np.array([[0, wr+0.4*np.sin((2*i+1)*np.pi/100), 0], [-wr-0.4*np.sin((2*i+1)*np.pi/100), 0, vr + 0.4*np.sin((2*i+1)*np.pi/100)], [0, 0, 0]])
    # A22 = alpha[i]*A1 + (1-alpha[i])*A2

    U1 = K_constant @ X1
    U2 = K @ X2
    A11 = np.array([[0, U1[:,0][1], 0],
                    [-U1[:,0][1], 0, vr + 0.4 * np.sin((2 * i + 1) * np.pi / 100)],
                    [0, 0, 0]])
    A22 = np.array([[0, U2[:,0][1], 0],
                    [-U2[:,0][1], 0, vr + 0.4 * np.sin((2 * i + 1) * np.pi / 100)],
                    [0, 0, 0]])

    error1 = rk(A11,X1,0.01,U1)
    error2 = rk(A22,X2,0.01,U2)


    x_e1.append(error1[0])
    y_e1.append(error1[1])
    theta_e1.append(error1[2])

    x_e2.append(error2[0])
    y_e2.append(error2[1])
    theta_e2.append(error2[2])

    x_follow1.append(x[i]-error1[0])
    y_follow1.append(y[i]-error1[1])
    theta_follow1.append((theta_l[i]-error1[2]))

    x_follow2.append(x[i]-error2[0])
    y_follow2.append(y[i]-error2[1])
    theta_follow2.append((theta_l[i]-error2[2]))

##############################################################
    # theta_follow1.append((theta_l[i] - error1[2]))
    # theta_follow2.append((theta_l[i] - error2[2]))
    #
    # # 에러 기반 follower x,y global position 계산
    # A1 = np.array([[math.cos(theta_follow1[-1]), math.sin(theta_follow1[-1])],
    #               [math.sin(theta_follow1[-1]), -math.cos(theta_follow1[-1])]]).reshape(2, 2)
    # A2 = np.array([[math.cos(theta_follow2[-1]), math.sin(theta_follow2[-1])],
    #                [math.sin(theta_follow2[-1]), -math.cos(theta_follow2[-1])]]).reshape(2, 2)
    # A_inv1 = np.linalg.inv(A1)
    # A_inv2 = np.linalg.inv(A2)
    # b1 = np.array([-error1[0] + x[i + 1] * math.cos(theta_follow1[-1]) + y[i + 1] * math.sin(theta_follow1[-1]),
    #               -error1[1] + x[i + 1] * math.sin(theta_follow1[-1]) - y[i + 1] * math.cos(
    #                   theta_follow1[-1])]).reshape(2, 1)
    # b2 = np.array([-error2[0] + x[i + 1] * math.cos(theta_follow2[-1]) + y[i + 1] * math.sin(theta_follow2[-1]),
    #                -error2[1] + x[i + 1] * math.sin(theta_follow2[-1]) - y[i + 1] * math.cos(
    #                    theta_follow2[-1])]).reshape(2, 1)
    # fgPosition1 = np.dot(A_inv1, b1)
    # fgPosition2 = np.dot(A_inv2, b2)
    #
    # # 에러로부터 follower x,y update
    # x_follow1.append(fgPosition1[0])
    # y_follow1.append(fgPosition1[1])
    #
    # x_follow2.append(fgPosition2[0])
    # y_follow2.append(fgPosition2[1])
##############################################################
# mse = np.zeros((2,1000))
# mse1 = np.zeros((2,1000))
# mse2 = np.zeros((2,1000))

mse = []
mse1 = []
mse2 = []

def calculate_mse(vector_list1, vector_list2):
    if len(vector_list1) != len(vector_list2):
        raise ValueError("Vector lists must have the same length")

    squared_errors = []
    for vec1, vec2 in zip(vector_list1, vector_list2):
        squared_error = sum([(x - y)**2 for x, y in zip(vec1, vec2)])
        squared_errors.append(squared_error)

    mse = sum(squared_errors) / len(vector_list1)
    return mse

# for i in range(1000):
#
#     mse[:, i] = np.array([x[i], y[i]])
#     if i == 0:
#         mse1[:, i] = np.array([x_follow1[0], y_follow1[0]])
#         mse2[:, i] = np.array([x_follow2[0], y_follow2[0]])
#
#     else:
#         mse1[:, i] = np.array([x_follow1[i][0], y_follow1[i][0]])
#         mse2[:, i] = np.array([x_follow2[i][0], y_follow2[i][0]])

for i in range(1000):
    mse.append((x[i],y[i]))

    if i==0:
        mse1.append((x_follow1[i], y_follow1[i]))
        mse2.append((x_follow2[i], y_follow2[i]))
    else:
        mse1.append((x_follow1[i][0],y_follow1[i][0]))
        mse2.append((x_follow2[i][0],y_follow2[i][0]))

mse1 = calculate_mse(mse,mse1)
mse2 = calculate_mse(mse,mse2)

print(mse1)
print(mse2)

# mse1 = calculate_mse(mse, mse1)
# mse2 = calculate_mse(mse, mse2)
# print("Position MSE for normal controller:", mse1)
# print("Position MSE for Proposed controller:", mse2)

# for i in range(1000):
#     mse.append(x[i] * x[i] + y[i] * y[i])
#     mse1.append(x_follow1[i] * x_follow1[i] + y_follow1[i] * y_follow1[i])
#     mse2.append(x_follow2[i] * x_follow2[i] + y_follow2[i] * y_follow2[i])
#
# from sklearn.metrics import mean_squared_error
# M1 = mean_squared_error(mse, mse1)
# M2 = mean_squared_error(mse, mse2)
# print("Position MSE for normal controller:", M1)
# print("Position MSE for Proposed controller:", M2)

tf = 10
ti = 0.01
tspan = np.arange(0,tf+ti,ti)

plt.figure(1)
plt.plot(x[:],y[:],label="Leader robot's trajectory")
plt.plot(x_follow1[:],y_follow1[:],label="Follower robot's trajectory")
plt.grid(True, which='both')
plt.legend()

plt.figure(2)
plt.plot(x[:],y[:],label="Leader robot's trajectory")
plt.plot(x_follow2[:],y_follow2[:],label="Follower robot's trajectory")
plt.grid(True, which='both')
plt.legend()


# plt.figure(3)
# plt.plot(tspan, x_e1[:])
# plt.plot(tspan, y_e1[:])
# plt.plot(tspan, theta_e1[:])
# plt.plot(tspan, x_e2[:], linestyle = ':')
# plt.plot(tspan, y_e2[:], linestyle = ':')
# plt.plot(tspan, theta_e2[:], linestyle = ':')
# plt.legend()
plt.show()
