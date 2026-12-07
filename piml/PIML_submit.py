import torch
import torch.nn as nn
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

wr = 1
vr = 1

tf = 10
ti = 0.01
tspan = np.arange(0,tf,ti)
sample_size = len(tspan)

#L = np.array([[6.], [3.5], [1.5]])
L = np.array([[6.], [24.], [25.]])
#L = np.array([[1.1055], [2.8342], [1.1872]])
C = np.array([1,0,0])
B = np.array([[-1, 0],[0, 0],[0, -1]])

X1_train = np.zeros((3,sample_size))
X2_train = np.zeros((3,sample_size))
X3_train = np.zeros((3,sample_size))
X4_train = np.zeros((3,sample_size))
X5_train = np.zeros((3,sample_size))
X1_test = np.zeros((3,sample_size))
X2_test = np.zeros((3,sample_size))
X3_test = np.zeros((3,sample_size))
X4_test = np.zeros((3,sample_size))
X5_test = np.zeros((3,sample_size))
X1_train_ob = np.zeros((3,sample_size))
X2_train_ob = np.zeros((3,sample_size))
X3_train_ob = np.zeros((3,sample_size))
X4_train_ob = np.zeros((3,sample_size))
X5_train_ob = np.zeros((3,sample_size))
X1_test_ob = np.zeros((3,sample_size))
X2_test_ob = np.zeros((3,sample_size))
X3_test_ob = np.zeros((3,sample_size))
X4_test_ob = np.zeros((3,sample_size))
X5_test_ob = np.zeros((3,sample_size))

temp1_train = np.zeros((1,sample_size))
temp2_train = np.zeros((1,sample_size))
temp3_train = np.zeros((1,sample_size))
temp4_train = np.zeros((1,sample_size))
temp5_train = np.zeros((1,sample_size))
temp1_test = np.zeros((1,sample_size))
temp2_test = np.zeros((1,sample_size))
temp3_test = np.zeros((1,sample_size))
temp4_test = np.zeros((1,sample_size))
temp5_test = np.zeros((1,sample_size))


error1_train = np.zeros((1,sample_size))
error2_train = np.zeros((1,sample_size))
error3_train = np.zeros((1,sample_size))
error4_train = np.zeros((1,sample_size))
error5_train = np.zeros((1,sample_size))
error1_test = np.zeros((1,sample_size))
error2_test = np.zeros((1,sample_size))
error3_test = np.zeros((1,sample_size))
error4_test = np.zeros((1,sample_size))
error5_test = np.zeros((1,sample_size))
X_hat = np.zeros((3,sample_size))


#X[:,0] = np.array([-1,0,0])
X1_train[:,0] = np.array([1,0,5])
X2_train[:,0] = np.array([1,0,5])
X3_train[:,0] = np.array([1,0,5])
X4_train[:,0] = np.array([1,0,5])
X5_train[:,0] = np.array([1,0,5])
X1_test[:,0] = np.array([-1,0,5])
X2_test[:,0] = np.array([-1,0,5])
X3_test[:,0] = np.array([-1,0,5])
X4_test[:,0] = np.array([-1,0,5])
X5_test[:,0] = np.array([-1,0,5])
X1_train_ob[:,0] = np.array([1,0,0])
X2_train_ob[:,0] = np.array([1,0,0])
X3_train_ob[:,0] = np.array([1,0,0])
X4_train_ob[:,0] = np.array([1,0,0])
X5_train_ob[:,0] = np.array([1,0,0])
X1_test_ob[:,0] = np.array([-1,0,0])
X2_test_ob[:,0] = np.array([-1,0,0])
X3_test_ob[:,0] = np.array([-1,0,0])
X4_test_ob[:,0] = np.array([-1,0,0])
X5_test_ob[:,0] = np.array([-1,0,0])

X_hat[:,0] = np.array([-1,0,5])


#X[:,0] = np.array([np.sqrt(2),0,0])

def plant(A, x, u):


    dx = A@x+B@u

    return dx

def plant_ob(A, x, u, e):

    dx = A@x+B@u+(L@e).reshape(3,1)

    return dx

def rk(A,x,t,u):

    k1 = plant(A, x, u) * t
    k2 = plant(A, x + k1 * 0.5, u) * t
    k3 = plant(A, x + k2 * 0.5, u) * t
    k4 = plant(A, x + k3, u) * t
    dx = x + ((k1 + k4) / 6 + (k2 + k3) / 3)

    return dx

def rk_ob(A,x,t,u,e):

    k1 = plant_ob(A, x, u, e) * t
    k2 = plant_ob(A, x + k1 * 0.5, u, e) * t
    k3 = plant_ob(A, x + k2 * 0.5, u, e) * t
    k4 = plant_ob(A, x + k3, u, e) * t
    dx = x + ((k1 + k4) / 6 + (k2 + k3) / 3)
    return dx



for i in range(sample_size-1):

    # A = np.array([[0, wr+ 0.4*np.sin((2*i+1)*np.pi/100), 0],
    #              [-wr- 0.4*np.sin((2*i+1)*np.pi/100), 0, vr + 0.4*np.sin((2*i+1)*np.pi/100)],
    #              [0, 0, 0]])
    A = np.array([[0, 1, 0],
                  [-1, 0, 1],
                  [0, 0, 0]])

    Un_train1 = (0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
        4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
    Un_train2 = 0.7-Un_train1
    Un_train3 = 1 - 2*Un_train1
    Un_train4 = (0.5 * np.cos(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.sin(
        4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
    Un_train5 = 0.7 - Un_train1
    Un_test1 = (0.5 * np.cos(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
        4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
    Un_test2 = 0.7-Un_test1
    Un_test3 = 1-2*Un_test1
    Un_test4 = (0.5 * np.cos(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
        4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
    Un_test5 = 0.7-Un_test4

    A_train1 = np.array([[0, wr + Un_train1, 0],
                        [-wr - Un_train1, 0, vr + Un_train1],
                        [0, 0, 0]])
    A_train2 = np.array([[0, wr + Un_train2, 0],
                        [-wr - Un_train2, 0, vr + Un_train2],
                        [0, 0, 0]])
    A_train3 = np.array([[0, wr + Un_train3, 0],
                        [-wr - Un_train3, 0, vr + Un_train3],
                        [0, 0, 0]])
    A_train4 = np.array([[0, wr + Un_train4, 0],
                        [-wr - Un_train4, 0, vr + Un_train4],
                        [0, 0, 0]])
    A_train5 = np.array([[0, wr + Un_train5, 0],
                        [-wr - Un_train5, 0, vr + Un_train5],
                        [0, 0, 0]])

    A_test1 = np.array([[0, wr+ Un_test1, 0],
                      [-wr- Un_test1, 0, vr + Un_test1],
                      [0, 0, 0]])
    A_test2 = np.array([[0, wr + Un_test2, 0],
                      [-wr - Un_test2, 0, vr + Un_test2],
                      [0, 0, 0]])
    A_test3 = np.array([[0, wr + Un_test3, 0],
                      [-wr - Un_test3, 0, vr + Un_test3],
                      [0, 0, 0]])
    A_test4 = np.array([[0, wr + Un_test4, 0],
                      [-wr - Un_test4, 0, vr + Un_test4],
                      [0, 0, 0]])
    A_test5 = np.array([[0, wr + Un_test5, 0],
                      [-wr - Un_test5, 0, vr + Un_test5],
                      [0, 0, 0]])

    u_train1 = np.array([[(vr + Un_train1) - 1], [(wr + Un_train1) - 1]])
    u_train2 = np.array([[(vr + Un_train2) - 1], [(wr + Un_train2) - 1]])
    u_train3 = np.array([[(vr + Un_train3) - 1], [(wr + Un_train3) - 1]])
    u_train4 = np.array([[(vr + Un_train4) - 1], [(wr + Un_train4) - 1]])
    u_train5 = np.array([[(vr + Un_train5) - 1], [(wr + Un_train5) - 1]])

    u_test1 = np.array([[(vr + Un_test1) - 1], [(wr + Un_test1) - 1]])
    u_test2 = np.array([[(vr + Un_test2) - 1], [(wr + Un_test2) - 1]])
    u_test3 = np.array([[(vr + Un_test3) - 1], [(wr + Un_test3) - 1]])
    u_test4 = np.array([[(vr + Un_test4) - 1], [(wr + Un_test4) - 1]])
    u_test5 = np.array([[(vr + Un_test5) - 1], [(wr + Un_test5) - 1]])

    error1_train[:, i] = C @ (X1_train[:, i] - X1_train_ob[:, i])
    error2_train[:, i] = C @ (X2_train[:, i] - X2_train_ob[:, i])
    error3_train[:, i] = C @ (X3_train[:, i] - X3_train_ob[:, i])
    error4_train[:, i] = C @ (X4_train[:, i] - X4_train_ob[:, i])
    error5_train[:, i] = C @ (X5_train[:, i] - X5_train_ob[:, i])

    temp1_train = rk(A_train1, X1_train[:, i].reshape(3, 1), ti, u_train1).reshape(3, 1)
    temp2_train = rk(A_train2, X2_train[:, i].reshape(3, 1), ti, u_train2).reshape(3, 1)
    temp3_train = rk(A_train3, X3_train[:, i].reshape(3, 1), ti, u_train3).reshape(3, 1)
    temp4_train = rk(A_train4, X4_train[:, i].reshape(3, 1), ti, u_train4).reshape(3, 1)
    temp5_train = rk(A_train5, X5_train[:, i].reshape(3, 1), ti, u_train5).reshape(3, 1)

    temp1_test = rk(A_test1, X1_test[:, i].reshape(3, 1), ti, u_test1).reshape(3, 1)
    temp2_test = rk(A_test2, X2_test[:, i].reshape(3, 1), ti, u_test2).reshape(3, 1)
    temp4_test = rk(A_test4, X4_test[:, i].reshape(3, 1), ti, u_test4).reshape(3, 1)
    temp3_test = rk(A_test3, X3_test[:, i].reshape(3, 1), ti, u_test3).reshape(3, 1)
    temp5_test = rk(A_test5, X5_test[:, i].reshape(3, 1), ti, u_test5).reshape(3, 1)

    X1_train[:, i + 1] = temp1_train.reshape(1, 3)
    X2_train[:, i + 1] = temp2_train.reshape(1, 3)
    X3_train[:, i + 1] = temp3_train.reshape(1, 3)
    X4_train[:, i + 1] = temp4_train.reshape(1, 3)
    X5_train[:, i + 1] = temp5_train.reshape(1, 3)

    X1_test[:, i + 1] = temp1_test.reshape(1, 3)
    X2_test[:, i + 1] = temp2_test.reshape(1, 3)
    X3_test[:, i + 1] = temp3_test.reshape(1, 3)
    X4_test[:, i + 1] = temp4_test.reshape(1, 3)
    X5_test[:, i + 1] = temp5_test.reshape(1, 3)

    temp1_ob_train = rk_ob(A_train1, X1_train_ob[:, i].reshape(3,1), ti, u_train1, error1_train[:, i]).reshape(3,1)
    temp2_ob_train = rk_ob(A_train2, X2_train_ob[:, i].reshape(3,1), ti, u_train2, error2_train[:, i]).reshape(3,1)
    temp3_ob_train = rk_ob(A_train3, X3_train_ob[:, i].reshape(3,1), ti, u_train3, error3_train[:, i]).reshape(3,1)
    temp4_ob_train = rk_ob(A_train4, X3_train_ob[:, i].reshape(3,1), ti, u_train4, error4_train[:, i]).reshape(3,1)
    temp5_ob_train = rk_ob(A_train5, X3_train_ob[:, i].reshape(3,1), ti, u_train5, error5_train[:, i]).reshape(3,1)

    temp1_ob_test = rk_ob(A_test1, X1_test_ob[:, i].reshape(3, 1), ti, u_test1, error1_test[:, i]).reshape(3,1)
    temp2_ob_test = rk_ob(A_test2, X2_test_ob[:, i].reshape(3, 1), ti, u_test2, error2_test[:, i]).reshape(3,1)
    temp3_ob_test = rk_ob(A_test3, X3_test_ob[:, i].reshape(3, 1), ti, u_test3, error3_test[:, i]).reshape(3,1)
    temp4_ob_test = rk_ob(A_test4, X3_test_ob[:, i].reshape(3, 1), ti, u_test4, error4_test[:, i]).reshape(3,1)
    temp5_ob_test = rk_ob(A_test5, X3_test_ob[:, i].reshape(3, 1), ti, u_test5, error5_test[:, i]).reshape(3,1)

    X1_train_ob[:, i + 1] = temp1_ob_train.reshape(1, 3)
    X2_train_ob[:, i + 1] = temp2_ob_train.reshape(1, 3)
    X3_train_ob[:, i + 1] = temp3_ob_train.reshape(1, 3)
    X4_train_ob[:, i + 1] = temp4_ob_train.reshape(1, 3)
    X5_train_ob[:, i + 1] = temp5_ob_train.reshape(1, 3)

    X1_test_ob[:, i + 1] = temp1_ob_test.reshape(1, 3)
    X2_test_ob[:, i + 1] = temp2_ob_test.reshape(1, 3)
    X3_test_ob[:, i + 1] = temp3_ob_test.reshape(1, 3)
    X4_test_ob[:, i + 1] = temp4_ob_test.reshape(1, 3)
    X5_test_ob[:, i + 1] = temp5_ob_test.reshape(1, 3)


gradient0 = np.gradient(X1_train_ob[0])*100
gradient1 = np.gradient(X1_train_ob[1])*100
gradient2 = np.gradient(X1_train_ob[2])*100

dx = np.vstack([gradient0, gradient1, gradient2])

rk_ob = X_hat

rk1 = X1_train
rk2 = X2_train
rk3 = X3_train
#X_hat = X

# Hyperparameters
LR = 1e-3
MAX_EPOCH = 1000
BATCH_SIZE = 256
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(DEVICE)
SAVE_MODEL = False
PLOT = True

# 초기 값
# 1000개의 3차원 벡터를 담을 리스트 생성
vectors1 = []
vectors2 = []

# 1000개의 벡터를 생성하여 리스트에 추가
for _ in range(np.size(tspan)):
    # x = np.random.randint(-1, 2)   # x 좌표
    # y = np.random.randint(-1, 2)   # y 좌표
    # z = np.random.randint(-1, 2)   # z 좌표
    # vectors.append([x, y, z])
    vectors1.append([1, 0, 5])


vectors1_array = np.array(vectors1)
vectors2_array = np.array(vectors2)

x0 = vectors1_array[:,0]
x1 = vectors1_array[:,1]
x2 = vectors1_array[:,2]


H = 128
# Neuronal Network
class NNfunc(nn.Module):
    def __init__(self):
        super(NNfunc, self).__init__()

        self.in_1 = nn.RNN(7, H, 3)
        self.in_2 = nn.RNN(H, H, 3)
        self.in_3 = nn.RNN(H, H, 3)
        self.in_4 = nn.Linear(H, H)
        self.in_5 = nn.Sequential(
            nn.Tanh(),
            nn.Linear(H, H),
            nn.Tanh(),
            nn.Linear(H, H),
        )
        self.in_6 = nn.Sequential(
            nn.Tanh(),
            nn.Linear(H, H),
            nn.Tanh(),
            nn.Linear(H, H),
        )
        self.in_7 = nn.Linear(H, 3)

        self.A1 = nn.Parameter(
            torch.tensor([[0,0.1,0],[-0.1,0,0.1],[0,0,0]]).to(DEVICE).to(torch.float32), requires_grad = False)

        self.BU = nn.Parameter(
            torch.tensor([0.3,0,0.1]).to(DEVICE).to(torch.float32), requires_grad = False
        )

        self.LC = nn.Parameter(torch.from_numpy(L @ C.reshape(1, 3)).to(DEVICE).to(torch.float32), requires_grad=False)

    def forward(self, input, is_train = False, y = None):

        x_hat1, states1 = self.in_1(input)
        x_hat2, states2 = self.in_2(x_hat1)
        x_hat3, states3 = self.in_3(x_hat1+x_hat2)
        x_hat4 = self.in_4(x_hat1+x_hat2+x_hat3)
        x_hat5 = self.in_5(x_hat4)
        x_hat6 = self.in_6(x_hat5)
        x_hat = self.in_7(x_hat6)
        dX_dt_gt = 0.

        if is_train:
            #print(np.shape(y))
            dX_dt_gt = ((self.A1 - self.LC) @ x_hat.T).T + self.BU + (self.LC @ y.T).T

        return x_hat, dX_dt_gt

class Engine:
    def __init__(self, model, optimizer, device):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.eps = torch.tensor(np.sqrt(torch.finfo(torch.float32).eps))

    def loss_fn(self, outputs, targets):
        return nn.L1Loss(reduction="mean")(outputs, targets)

    # Training Function
    def train(self, data_loader):
        self.model.train()
        final_loss = 0
        for X, y in data_loader:
            X = X.type(torch.float32).to(self.device)
            X.requires_grad=True # 텐서에 대한 기울기를 저장한다.
            y = y.type(torch.float32).to(self.device)

            X_hat, dX_dt_gt = self.model(X, is_train=True, y=y)
            X0, X1, X2 = X_hat[:, 0], X_hat[:, 1], X_hat[:, 2]

            dX0_dt = torch.autograd.grad(X0, X, torch.ones_like(X0), retain_graph=True, allow_unused=True)[0]
            dX1_dt = torch.autograd.grad(X1, X, torch.ones_like(X1), retain_graph=True, allow_unused=True)[0]
            dX2_dt = torch.autograd.grad(X2, X, torch.ones_like(X2), retain_graph=True, allow_unused=True)[0]

            dX_dt = torch.cat([dX0_dt[:,0].reshape(-1,1), dX1_dt[:,0].reshape(-1,1), dX2_dt[:,0].reshape(-1,1)], dim=1)

            self.optimizer.zero_grad()

            loss1 = self.loss_fn(X_hat, y)  # see eq. 6
            #loss2 = self.loss_fn(dX_dt_gt, dX_dt)
            loss = loss1 #+ loss2
            loss.backward()
            self.optimizer.step()
            final_loss += loss.item()
        return final_loss / len(data_loader), loss1

    # Evaluation Function
    def evaluate(self, data_loader):
        self.model.eval()
        final_loss = 0
        for X, y in data_loader:

            X = X.type(torch.float32).to(self.device)
            y = y.type(torch.float32).to(self.device)

            X_hat, _ =  self.model(X, False)  # see eq. 5 and 8
            loss = self.loss_fn(X_hat, y)  # see Eq. 6
            final_loss += loss.item()
        return final_loss / len(data_loader)

y1 = X1_train_ob
y2 = X2_train_ob
y3 = X3_train_ob
y4 = X4_train_ob
y5 = X5_train_ob

train1_input = np.vstack((tspan, x0, x1, x2, X1_train_ob[0], X1_train_ob[1], X1_train_ob[2]))
train2_input = np.vstack((tspan, x0, x1, x2, X2_train_ob[0], X2_train_ob[1], X2_train_ob[2]))
train3_input = np.vstack((tspan, x0, x1, x2, X3_train_ob[0], X3_train_ob[1], X3_train_ob[2]))
train4_input = np.vstack((tspan, x0, x1, x2, X4_train_ob[0], X4_train_ob[1], X4_train_ob[2]))
train5_input = np.vstack((tspan, x0, x1, x2, X5_train_ob[0], X5_train_ob[1], X5_train_ob[2]))
e = np.arange(1,MAX_EPOCH+1)
loss = np.zeros(MAX_EPOCH)
model = NNfunc().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
eng = Engine(model, optimizer, device=DEVICE)

for epoch in range(MAX_EPOCH):


    if epoch<999:
        if epoch == 1:
            model = NNfunc().to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            eng = Engine(model, optimizer, device=DEVICE)
        else:
            X_train, X_val, y_train, y_val = map(torch.tensor, train_test_split(train1_input.T, y1.T, test_size=0.6
                                                                            , random_state=42))

            train_dataloader = DataLoader(TensorDataset(X_train, y_train),
                                      batch_size=BATCH_SIZE,
                                      pin_memory=True, shuffle=True)

            val_dataloader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE,
                                    pin_memory=True, shuffle=True)

            train_loss, loss1 = eng.train(data_loader=train_dataloader)
            loss[epoch] = train_loss

            val_loss = eng.evaluate(data_loader=val_dataloader)
    elif 999<epoch<1999:
        if epoch == 1000:
            model = NNfunc().to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            eng = Engine(model, optimizer, device=DEVICE)
        else:
            X_train, X_val, y_train, y_val = map(torch.tensor, train_test_split(train2_input.T, y2.T, test_size=0.6
                                                                            , random_state=42))

            train_dataloader = DataLoader(TensorDataset(X_train, y_train),
                                      batch_size=BATCH_SIZE,
                                      pin_memory=True, shuffle=True)

            val_dataloader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE,
                                    pin_memory=True, shuffle=True)

            train_loss, loss1 = eng.train(data_loader=train_dataloader)
            loss[epoch] = train_loss

            val_loss = eng.evaluate(data_loader=val_dataloader)

    elif 1999<epoch<2999:
        if epoch == 2000:
            model = NNfunc().to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            eng = Engine(model, optimizer, device=DEVICE)
        else:
            X_train, X_val, y_train, y_val = map(torch.tensor, train_test_split(train3_input.T, y3.T, test_size=0.6
                                                                            , random_state=42))

            train_dataloader = DataLoader(TensorDataset(X_train, y_train),
                                      batch_size=BATCH_SIZE,
                                      pin_memory=True, shuffle=True)

            val_dataloader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE,
                                    pin_memory=True, shuffle=True)

            train_loss, loss1 = eng.train(data_loader=train_dataloader)
            loss[epoch] = train_loss

            val_loss = eng.evaluate(data_loader=val_dataloader)

    elif 2999<epoch<3999:
        if epoch == 3000:
            model = NNfunc().to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            eng = Engine(model, optimizer, device=DEVICE)
        else:
            X_train, X_val, y_train, y_val = map(torch.tensor, train_test_split(train4_input.T, y4.T, test_size=0.6
                                                                            , random_state=42))

            train_dataloader = DataLoader(TensorDataset(X_train, y_train),
                                      batch_size=BATCH_SIZE,
                                      pin_memory=True, shuffle=True)

            val_dataloader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE,
                                    pin_memory=True, shuffle=True)

            train_loss, loss1 = eng.train(data_loader=train_dataloader)
            loss[epoch] = train_loss

            val_loss = eng.evaluate(data_loader=val_dataloader)

    else:
        if epoch == 4000:
            model = NNfunc().to(DEVICE)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            eng = Engine(model, optimizer, device=DEVICE)
        else:
            X_train, X_val, y_train, y_val = map(torch.tensor, train_test_split(train5_input.T, y5.T, test_size=0.6
                                                                            , random_state=42))

            train_dataloader = DataLoader(TensorDataset(X_train, y_train),
                                      batch_size=BATCH_SIZE,
                                      pin_memory=True, shuffle=True)

            val_dataloader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE,
                                    pin_memory=True, shuffle=True)

            train_loss, loss1 = eng.train(data_loader=train_dataloader)
            loss[epoch] = train_loss

            val_loss = eng.evaluate(data_loader=val_dataloader)

    if epoch == 0 or (epoch+1)%5 == 0:
        print(f"Epoch: {epoch+1},\t Train Loss: {train_loss},\t Validation Loss: {val_loss}")
        print(f"Observer Error: {loss1}")



# 모델을 저장할 경로와 파일 이름 지정
model_path = "model_five_init_1.pth"

# 모델 저장
torch.save(model.state_dict(), model_path)

# 모델의 가중치와 편향 불러오기
model.load_state_dict(torch.load(model_path))

y = np.vstack((tspan, x0, x1, x2, X1_train_ob[0], X1_train_ob[1], X2_train_ob[2]))

# 테스트 데이터를 PyTorch Tensor로 변환하고 GPU에 전달 (필요 시)
X_test_tensor = torch.tensor(y.T, dtype=torch.float32).to(DEVICE)

# 모델에 테스트 데이터 전달하여 예측 수행
with torch.no_grad():
    y_pred, grad = model(X_test_tensor, is_train=False)  # is_train=False로 설정하여 예측 모드로 전환

# 예측 결과를 CPU로 이동하고 NumPy 배열로 변환
y_pred = y_pred.cpu().numpy()


m = 3
n = 0.5
A1 = np.array([[0, m, 0],[-m, 0, m],[0, 0, 0]])
A2 = np.array([[0, n, 0],[-n, 0, n],[0, 0, 0]])

x_hat = np.vstack([x0, x1, x2])
x_hat_piml = np.vstack([y_pred.T[0], y_pred.T[1], y_pred.T[2]])
alpha = np.arange(0,1,0.001)
norm1 = np.arange(0,1,0.001).tolist()
norm2 = np.arange(0,1,0.001).tolist()
value1 = np.zeros((3, len(alpha)))
value2 = np.zeros((3, len(alpha)))
final1 = np.arange(0,tf,ti)
final2 = np.arange(0,tf,ti)
real_alpha = np.arange(0,tf,ti)


for i in range(np.size(tspan)):

    for j in range(np.size(alpha)):

        if i == np.size(tspan)-1:

            value1[:, j] = alpha[j] * (A1 - A2) @ (x_hat[:,i-1] + x_hat[:,i]) + A2 @ (x_hat[:,i-1] + x_hat[:,i]) - (dx[:,i-1] + dx[:,i])
            value2[:, j] = alpha[j] * (A1 - A2) @ (x_hat_piml[:, i-1] + x_hat_piml[:, i]) + A2 @ (x_hat_piml[:, i-1] + x_hat_piml[:, i]) - (dx[:, i-1] + dx[:, i])

            norm1[j] = value1[:,j][0] ** 2 + value1[:,j][1] ** 2 + value1[:,j][2] ** 2
            norm2[j] = value2[:,j][0] ** 2 + value2[:,j][1] ** 2 + value2[:,j][2] ** 2
        else:
            value1[:, j] = alpha[j] * (A1 - A2) @ (x_hat[:,i] + x_hat[:,i + 1]) + A2 @ (x_hat[:,i] + x_hat[:,i + 1]) - (dx[:,i] + dx[:,i + 1])

            value2[:, j] = alpha[j] * (A1 - A2) @ (x_hat_piml[:, i] + x_hat_piml[:, i + 1]) + A2 @ (
                        x_hat_piml[:, i] + x_hat_piml[:, i + 1]) - (dx[:, i] + dx[:, i + 1])

            norm1[j] = value1[:,j][0] ** 2 + value1[:,j][1] ** 2 + value1[:,j][2] ** 2
            norm2[j] = value2[:, j][0] ** 2 + value2[:, j][1] ** 2 + value2[:, j][2] ** 2

    final1[i] = alpha[norm1.index(min(norm1))]
    final2[i] = alpha[norm2.index(min(norm2))]

for i in range(np.size(tspan)):
    #real_alpha[i+1] = (0.4+0.4*np.sin((2*i+1)*np.pi/100))/0.8
    Un = (0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
        4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
    real_alpha[i] = (1-n+(Un))/(m-n)

tf = 20
ti = 0.01
tspan1 = np.arange(0, tf, ti)
sample_size1 = len(tspan1)

X = np.zeros((3, sample_size1))

Leader = np.zeros((3, sample_size1))
Follower = np.zeros((3, sample_size1))

U_leader = np.zeros((2, sample_size1))
U_follower = np.zeros((2, sample_size1))
U_e = np.zeros((2, sample_size1))

Leader[:,0] = np.array([1, 0, 0])
Follower[:,0] = np.array([0, 0, 0])


X[:,0] = Leader[:,0]-Follower[:,0]

K1 = np.array([[0.9733,0.1368,0.1110],[-0.8583,1.3540,0.8570]]) # Best Solution
K2 = np.array([[0.7778,-0.1246,0.0085],[-0.0992,0.2957,0.5439]]) # Best Solution
K_constant = np.array([[0.9106,-0.2211,-0.0829],[-0.3281,0.5162,0.9646]])


def Eplant(A, x, u):

    dx = A@x+B@u

    return dx


def LFplant(x, u):

    dx1 = u[0] * np.cos(x[2])
    dx2 = u[0] * np.sin(x[2])
    dx3 = u[1]
    dx = np.array([dx1, dx2, dx3])
    return dx


def rke(A, x, u, t):
    k1 = Eplant(A, x, u) * t
    k2 = Eplant(A, x + k1 * 0.5, u) * t
    k3 = Eplant(A, x + k2 * 0.5, u) * t
    k4 = Eplant(A, x + k3, u) * t
    dx = x + ((k1 + k4) / 6 + (k2 + k3) / 3)
    return dx


def rkLF(x, u, t):

    k1 = LFplant(x, u) * t
    k1 = k1.reshape(1,3)[0]
    k2 = LFplant(x + k1 * 0.5, u) * t
    k2 = k2.reshape(1, 3)[0]
    k3 = LFplant(x + k2 * 0.5, u) * t
    k3 = k3.reshape(1, 3)[0]
    k4 = LFplant(x + k3, u) * t
    k4 = k4.reshape(1, 3)[0]
    dx = x + ((k1 + k4) / 6 + (k2 + k3) / 3)
    return dx


m = 3
n = 0.5

B = np.array([[-1, 0], [0, 0], [0, -1]])
Un = np.zeros((1,sample_size1))
Un1 = np.zeros((1,sample_size1))
Un2 = np.zeros((1,sample_size1))
for i in range(sample_size1-1):

    Un[0][i] = (0.5 * np.sin(2 * np.pi * (ti * i + 2) / 6 + 1) + 0.5 * np.cos(
        4 * np.pi * (ti * i + 2) / 6) + 1) * 1 / np.sqrt((ti * i + 2) + 1)
    Un1[0][i] = 1+Un[0][i]
    Un2[0][i] = 1-Un[0][i]


    if  i<1000 :
        vr_true = Un1[0][i]
        wr_true = Un2[0][i]
        vr = m * final2[i] + n * (1 - final2[i])
        wr = 1 + dx[2][i]
        K = final2[i] * K1 + (1 - final2[i]) * K2
        UL = np.array([vr_true, wr_true])
        UF = K @ X[:, i]+UL
        #U = UF - np.array([Un1[0][i], Un2[0][i]])
        U = UF - UL

    else:
        vr = 0
        wr = 0
        UL = np.array([vr, wr])
        UF = K_constant @ X[:, i] + UL
        U = UF

    # 제어 입력

    #UF = K_constant @ X[:, i]



    A = np.array([[0, UF[1], 0],
                    [-UF[1], 0, vr],
                    [0, 0, 0]])

    # 에러 다이나믹스
    X[:, i + 1] = rke(A, X[:, i], U, ti)

    U_leader[:,i] = UL
    U_follower[:, i] = UF
    U_e[:,i] = UF - np.array([Un1[0][i], Un2[0][i]])
    Leader[:, i + 1] = rkLF(Leader[:, i], UL, ti)
    Follower[:, i + 1] = rkLF(Follower[:, i], UF, ti)

plt.figure(1)
plt.plot(tspan,final2, label='State observer based PIML method')
plt.plot(tspan,real_alpha, label='Numerical method')
plt.title("Estimated parameter")
plt.xlabel("Time")
plt.grid(True, which='both')
plt.legend()

plt.figure(2)
plt.plot(tspan[None, :][0], rk1.T, label='True Solution')
plt.plot(tspan[None, :][0], y_pred, label='Estimated solution', linestyle = ':')
plt.grid(True, which='both')
plt.xlabel('Time')
plt.ylabel('State')
plt.title('Estimated State Using State-Observer based PIML')
plt.legend()

plt.figure(3)
plt.plot(e,loss)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss function')

plt.figure(4)
plt.plot(Leader[0,:],Leader[1,:], label = 'Leader')
plt.plot(Follower[0,:],Follower[1,:], label = 'Follower')
plt.grid(True, which='both')
plt.xlabel("x")
plt.ylabel("y")
plt.title("Leader-Follower Trajectory")
plt.legend()

plt.figure(5)
plt.plot(tspan1, X[0], label = 'error_x')
plt.plot(tspan1, X[1], label = 'error_y')
plt.plot(tspan1, X[2], label = 'error_theta')
plt.grid(True, which='both')
plt.xlabel("Time")
plt.ylabel("error")
plt.title("Leader-Follower Position Error")
plt.legend()


plt.show()
# Xt1 = np.vstack((tspan, xt0, xt1, xt2, rk_ob[0, :], rk_ob[1, :], rk_ob[2, :]))
# yt_hat, _ = model(torch.from_numpy(Xt1.T).to(DEVICE).to(torch.float32))
# yt_hat = yt_hat.cpu().detach()
#
# plt.figure(3)
# plt.plot(tspan[None, :][0], Xt.T, label='True Solution')
# plt.plot(tspan[None, :][0], yt_hat, label='Learned Network', linestyle = ':')


# mse = []
# mse1 = []
#
# for i in range(1000):
#     mse.append(y[0,:][i] * y[0,:][i] + y[1,:][i] * y[1,:][i] + y[2,:][i] * y[2,:][i])
#     mse1.append(y_hat.T[0,:][i] * y_hat.T[0,:][i] + y_hat.T[1,:][i] * y_hat.T[1,:][i] + y_hat.T[2,:][i] * y_hat.T[2,:][i])
#
# from sklearn.metrics import mean_squared_error
# M = mean_squared_error(mse, mse1)
#
# print("State Estimation Error(MSE): ", M)

#################
# MSE = []
# MSE1 = []
#
# def calculate_mse(vector_list1, vector_list2):
#     if len(vector_list1) != len(vector_list2):
#         raise ValueError("Vector lists must have the same length")
#
#     squared_errors = []
#     for vec1, vec2 in zip(vector_list1, vector_list2):
#         squared_error = sum([(x - y)**2 for x, y in zip(vec1, vec2)])
#         squared_errors.append(squared_error)
#
#     mse = sum(squared_errors) / len(vector_list1)
#     return mse
#
# for i in range(1000):
#
#     MSE.append((y[0][i], y[1][i], y[2][i]))
#     MSE1.append((y_hat.T[0][i].tolist(), y_hat.T[1][i].tolist(), y_hat.T[2][i].tolist()))
#
# MSE_final = calculate_mse(MSE,MSE1)
#
# conv_rate = np.gradient(loss)*100

# plt.figure(3)
# plt.plot(tspan, conv_rate)

# print("MSE:", MSE_final)


