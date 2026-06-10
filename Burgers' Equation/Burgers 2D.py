import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd
import time
from pyDOE import lhs
import torch.nn.functional as F
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

seed = 1234
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# nu = 0.01/np.pi
Nx, Ny, Nt = 31, 31, 51
N_f = 25000
class PINN(nn.Module):
  def __init__(self):
    super(PINN, self).__init__()

    self.net = nn.Sequential(
        nn.Linear(3, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 2),
        nn.Tanh()
    )

  def forward(self, x, y, t):
      inputs = torch.cat([x, y, t], dim = 1)
      return self.net(inputs)

model = PINN().to(device)

def gradients(u, x):
  return torch.autograd.grad(
      u, x,
      grad_outputs = torch.ones_like(u),
      create_graph=True
  )[0]

def pde_residual(x, y, t):
    x.requires_grad_(True)
    y.requires_grad_(True)
    t.requires_grad_(True)
    u, v, = model(x, y, t)[:, 0:1], model(x, y, t)[:, 1:2]
    dudt = gradients(u, t)
    dvdt = gradients(v, t)
    dudx = gradients(u, x)
    dvdx = gradients(v, x)
    dudy = gradients(u, y)
    dvdy = gradients(v, y)
    d2udx2 = gradients(dudx, x)
    d2vdx2 = gradients(dvdx, x)
    d2udy2 = gradients(dudy, y)
    d2vdy2 = gradients(dvdy, y)
    f1 = dudt+u*dudx+v*dudy#-nu*(d2udx2+d2udy2)
    f2 = dvdt+u*dvdx+v*dvdy#-nu*(d2vdx2+d2vdy2)
    return f1, f2

x = torch.linspace(0, 1, Nx)
y = torch.linspace(0, 1, Ny)
t = torch.linspace(0, 1, Nt)
T, X, Y = torch.meshgrid(t, x, y)

X_star = (torch.vstack([X.flatten(), Y.flatten(), T.flatten()]).T).to(device)

T0 = torch.hstack([X[0:1, :, :].reshape(Nx*Ny, 1), Y[0:1, :, :].reshape(Nx*Ny, 1), T[0:1, :, :].reshape(Nx*Ny, 1)])
X0 = torch.hstack([X[:, 0:1, :].reshape(Ny*Nt, 1), Y[:, 0:1, :].reshape(Ny*Nt, 1), T[:, 0:1, :].reshape(Ny*Nt, 1)])
X1 = torch.hstack([X[:, -1:, :].reshape(Ny*Nt, 1), Y[:, -1:, :].reshape(Ny*Nt, 1), T[:, -1:, :].reshape(Ny*Nt, 1)])
Y0 = torch.hstack([X[:, :, 0:1].reshape(Nx*Nt, 1), Y[:, :, 0:1].reshape(Nx*Nt, 1), T[:, :, 0:1].reshape(Nx*Nt, 1)])
Y1 = torch.hstack([X[:, :, -1:].reshape(Nx*Nt, 1), Y[:, :, -1:].reshape(Nx*Nt, 1), T[:, :, -1:].reshape(Nx*Nt, 1)])

X_train = torch.vstack([T0, X0, X1, Y0, Y1]).to(device)


ut0 = torch.exp(-1/2*(T0[:, 0:1]-0.5)**2/0.1**2-1/2*(T0[:, 1:2]-0.5)**2/0.1**2)
ux0 = torch.zeros_like(X0[:, 0:1])
ux1 = torch.zeros_like(X1[:, 0:1])
uy0 = torch.zeros_like(Y0[:, 0:1])
uy1 = torch.zeros_like(Y1[:, 0:1])

vt0 = torch.exp(-1/2*(T0[:, 0:1]-0.5)**2/0.1**2-1/2*(T0[:, 1:2]-0.5)**2/0.1**2)
vx0 = torch.zeros_like(X0[:, 0:1])
vx1 = torch.zeros_like(X1[:, 0:1])
vy0 = torch.zeros_like(Y0[:, 0:1])
vy1 = torch.zeros_like(Y1[:, 0:1])

datau = torch.vstack([ut0, ux0, ux1, uy0, uy1]).to(device)
datav = torch.vstack([vt0, vx0, vx1, vy0, vy1]).to(device)
lb = torch.tensor([0, 0, 0])
ub = torch.tensor([1, 1, 1])
colloc = lb + (ub-lb)*lhs(3, N_f)
colloc = torch.tensor(colloc, dtype=torch.float32).cuda()

def loss_function():
  f1, f2 = pde_residual(colloc[:, 0:1], colloc[:, 1:2], colloc[:, 2:3])
  loss_pde = torch.mean(f1**2)+torch.mean(f2**2)

  u_pred, v_pred = model(X_train[:, 0:1], X_train[:, 1:2], X_train[:, 2:3])[:, 0:1], model(X_train[:, 0:1], X_train[:, 1:2], X_train[:, 2:3])[:, 1:2]
  loss_u = torch.mean((u_pred-datau)**2)
  loss_v = torch.mean((v_pred-datav)**2)
  return loss_pde, loss_u, loss_v


optimizer = torch.optim.LBFGS(
    model.parameters(),
    lr=1,
    max_iter=15,
    tolerance_grad=1e-7,
    tolerance_change=1.0 * np.finfo(float).eps,
    history_size = 50
)

inner_iter = [0]  # use a list so closure can modify it

def closure():
    optimizer.zero_grad()
    loss_pde, loss_u, loss_v = loss_function()
    loss = loss_pde+loss_u+loss_v
    loss.backward()
    return loss
start = time.time()
for i in range(1000):
    optimizer.step(closure)
    with torch.enable_grad():
        loss_pde, loss_u, loss_v = loss_function()
        # loss_data = loss_bc + loss_ic
        loss = loss_pde+loss_u+loss_v

    print(f"Iter {i+1} | Loss: {loss.item():.8f} | Loss_PDE: {loss_pde.item():.8f} | Loss_u: {loss_u.item():.8f} | Loss_v: {loss_v.item():.8f}")
print('Time Elapsed:', time.time()-start, ' sec')

u_pred, v_pred = model(X_star[:, 0:1], X_star[:, 1:2], X_star[:, 2:3])[:, 0:1], model(X_star[:, 0:1], X_star[:, 1:2], X_star[:, 2:3])[:, 1:2]

u_pred = u_pred.reshape(Nt, Nx*Ny).detach().cpu().numpy()
v_pred = v_pred.reshape(Nt, Nx*Ny).detach().cpu().numpy()

pd.DataFrame(u_pred).to_csv('/raid/home/arun/ConvolutionPINN/BurgersU.csv', index = False)
pd.DataFrame(v_pred).to_csv('/raid/home/arun/ConvolutionPINN/BurgersV.csv', index = False)