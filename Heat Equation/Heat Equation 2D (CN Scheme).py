import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import griddata
from pyDOE import lhs
import time
import os
import pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

np.random.seed(1234)
tf.set_random_seed(1234)

pi = np.pi
N_f = 20000
k=0.05
#k=0.1
Nx=101
Ny=101
Nt=101


#dx = 0.02
#dy = 0.02
#dt = 0.02

x = np.linspace(0,1,Nx)
y = np.linspace(0,1,Ny)
t = np.linspace(0,1,Nt)
dx = x[1]-x[0]
dt = t[1]-t[0]
dy = y[1]-y[0]
sigma_x=0.07
sigma_y=0.07

X, Y, T = np.meshgrid(x, y, t, indexing='ij')

X_star = np.hstack((X.flatten()[:, None],Y.flatten()[:, None],T.flatten()[:, None]))


X0 = X[:, :, 0]
Y0 = Y[:, :, 0]
T0 = T[:, :, 0]

xt0 = np.hstack((X0.flatten()[:, None],Y0.flatten()[:, None],T0.flatten()[:, None]))

#u0 = np.sin(pi*xt0[:,0:1]) * np.sin(pi*xt0[:,1:2])
u0=  np.exp(-((xt0[:,0:1]-0.5)**2)/(2*sigma_x**2)) * np.exp(-((xt0[:,1:2]-0.5)**2)/(2*sigma_y**2))

x_train = xt0
u_train = u0


# PERIODIC BOUNDARY POINTS

# x = 0 and x = 1
x_lb = np.hstack((X[0,:,:].flatten()[:,None],Y[0,:,:].flatten()[:,None],T[0,:,:].flatten()[:,None]))

x_ub = np.hstack((X[-1,:,:].flatten()[:,None],Y[-1,:,:].flatten()[:,None],T[-1,:,:].flatten()[:,None]))

# y = 0 and y = 1
y_lb = np.hstack((X[:,0,:].flatten()[:,None],Y[:,0,:].flatten()[:,None],T[:,0,:].flatten()[:,None]))

y_ub = np.hstack((X[:,-1,:].flatten()[:,None],Y[:,-1,:].flatten()[:,None],T[:,-1,:].flatten()[:,None]))

lb = X_star.min(0)
ub = X_star.max(0)

colloc = lb + (ub - lb) * lhs(3, N_f)
x = np.append(x, x[0])
x = np.insert(x, 0, x[-2])

y = np.append(y, y[0])
y = np.insert(y, 0, y[-2])

X, Y, T = np.meshgrid(x, y, t, indexing='ij')

X_star = np.hstack((X.flatten()[:, None],Y.flatten()[:, None],T.flatten()[:, None]))




# =========================
# PINN CLASS
# =========================
class PINN:
    def __init__(self, x_train, u_train, mesh, colloc, ub, lb, layers):
        self.x = x_train[:,0:1]
        self.y = x_train[:,1:2]
        self.t = x_train[:,2:3]

        self.ax = colloc[:,0:1]
        self.ay = colloc[:,1:2]
        self.at = colloc[:,2:3]

        self.xgrid = mesh[:,0:1]
        self.ygrid = mesh[:,1:2]
        self.tgrid = mesh[:,2:3]

        self.ub = ub
        self.lb = lb
        self.u = u_train

        self.layers = layers
        self.weights, self.biases = self.initialise_network(layers)
        self.W_conv = tf.Variable(dt*np.array([[0, -k/(2*dx**2), 0],[-k/(2*dy**2), -1/dt + k/dx**2 + k/dy**2, -k/(2*dy**2)],[0, -k/(2*dx**2), 0]], dtype=np.float32))
        self.W_conv = tf.reshape(self.W_conv, [3, 3, 1, 1])
        self.W2_conv = tf.Variable(dt*np.array([[0, -k/(2*dx**2), 0],[-k/(2*dy**2),   k/dx**2 + k/dy**2, -k/(2*dy**2)],[0, -k/(2*dx**2), 0]], dtype=np.float32))
        self.W2_conv = tf.reshape(self.W2_conv, [3, 3, 1, 1])


        self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True, log_device_placement=True))

        self.learning_rate = tf.placeholder(tf.float32, shape=[])

        self.xp = tf.placeholder(tf.float32, shape = [None, self.x.shape[1]])
        self.yp = tf.placeholder(tf.float32, shape = [None, self.y.shape[1]])
        self.tp = tf.placeholder(tf.float32, shape = [None, self.t.shape[1]])
        self.xgp = tf.placeholder(tf.float32, shape = [None, self.xgrid.shape[1]])
        self.ygp = tf.placeholder(tf.float32, shape = [None, self.ygrid.shape[1]])

        self.tgp = tf.placeholder(tf.float32, shape = [None, self.tgrid.shape[1]])


        self.axp = tf.placeholder(tf.float32, shape = [None, self.ax.shape[1]])
        self.ayp = tf.placeholder(tf.float32, shape = [None, self.ay.shape[1]])
        self.atp = tf.placeholder(tf.float32, shape = [None, self.at.shape[1]])

        self.x_lb = tf.placeholder(tf.float32, [None,1])
        self.y_lb = tf.placeholder(tf.float32, [None,1])
        self.t_lb = tf.placeholder(tf.float32, [None,1])

        self.x_ub = tf.placeholder(tf.float32, [None,1])
        self.y_ub = tf.placeholder(tf.float32, [None,1])
        self.t_ub = tf.placeholder(tf.float32, [None,1])

        self.x_lb_y = tf.placeholder(tf.float32, [None,1])
        self.y_lb_y = tf.placeholder(tf.float32, [None,1])
        self.t_lb_y = tf.placeholder(tf.float32, [None,1])

        self.x_ub_y = tf.placeholder(tf.float32, [None,1])
        self.y_ub_y = tf.placeholder(tf.float32, [None,1])
        self.t_ub_y = tf.placeholder(tf.float32, [None,1])

        self.up = tf.placeholder(tf.float32, shape = [None, self.u.shape[1]])

        
        self.uhat = self.neunet(self.xp, self.yp, self.tp)
        #self.pde_res = self.pde_reg(self.xgp, self.ygp, self.tgp)

        self.pde_res = self.pde_reg(self.axp, self.ayp, self.atp)
        self.ugrid = self.neunet(self.xgp, self.ygp, self.tgp)

        # periodic 
        self.u_lb = self.neunet(self.x_lb, self.y_lb, self.t_lb)
        self.u_ub = self.neunet(self.x_ub, self.y_ub, self.t_ub)

        self.u_lb_y = self.neunet(self.x_lb_y, self.y_lb_y, self.t_lb_y)
        self.u_ub_y = self.neunet(self.x_ub_y, self.y_ub_y, self.t_ub_y)

        self.ugridmat = tf.reshape(self.ugrid, [Nx+2, Ny+2, Nt])
        self.lossgrid = 0
        for n in range(Nt-1):
            Tk = tf.reshape(self.ugridmat[:,:,n], [1, Nx+2, Ny+2, 1]) # time slice n
            Tk1 = tf.reshape(self.ugridmat[:,:,n+1], [1, Nx+2, Ny+2, 1])
            conv_old = tf.nn.conv2d(Tk, self.W_conv,strides=[1,1,1,1],padding='VALID')
            conv_old = tf.squeeze(conv_old, axis=0)
            conv_old = tf.squeeze(conv_old, axis=2)
            conv_new = tf.nn.conv2d(Tk1, self.W2_conv,strides=[1,1,1,1],padding='VALID')
            conv_new = tf.squeeze(conv_new, axis=0)
            conv_new = tf.squeeze(conv_new, axis=2)
            error = self.ugridmat[1:-1,1:-1,n+1]+conv_old + conv_new
            self.lossgrid = self.lossgrid+tf.reduce_mean(tf.square(error))
             
             

        self.loss_ib = tf.reduce_mean(tf.square(self.uhat - self.up))
        self.loss_pde = tf.reduce_mean(tf.square(self.pde_res))
        self.loss_per = tf.reduce_mean(tf.square(self.u_lb - self.u_ub)) + tf.reduce_mean(tf.square(self.u_lb_y - self.u_ub_y))

        self.loss = self.loss_ib + self.loss_pde + self.lossgrid + self.loss_per

        self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss, method = 'L-BFGS-B', options = {'maxiter': 10000, 'maxfun': 50000, 'maxcor': 50, 'maxls': 50, 'ftol' :1.0 * np.finfo(float).eps})
        init = tf.global_variables_initializer()
        self.sess.run(init)

        

    def initialise_network(self, layers):
        Weights = []
        Biases = []
        for l in range(len(layers)-1):
            std = (2/(layers[l]+layers[l+1]))**0.5
            W = tf.Variable(tf.truncated_normal([layers[l], layers[l + 1]], mean=0, stddev = std), dtype=tf.float32)
            B = tf.Variable(tf.zeros([layers[l + 1]]), dtype=tf.float32)
            Weights.append(W)
            Biases.append(B)
        return Weights, Biases

    def neural_net(self, X, weights, biases):
        L = len(weights) + 1
        A0 = 2*(X-self.lb)/(self.ub-self.lb)-1
        # A0 = X
        W = weights[0]
        b = biases[0]
        Z = tf.add(tf.matmul(A0, W), b)
        A = tf.tanh(Z)
        for l in range(1, L-2):
            W = weights[l]
            b = biases[l]
            Z = tf.add(tf.matmul(A, W), b)
            A = tf.tanh(Z)
        W = weights[-1]
        b = biases[-1]
        Z = tf.add(tf.matmul(A, W), b)
        #Y = tf.tanh(Z)
        Y = Z
        return Y

    def neunet(self, x, y, t):
        return self.neural_net(tf.concat([x,y,t],1), self.weights, self.biases)

    def pde_reg(self, x, y, t):
        u = self.neunet(x,y,t)

        ut = tf.gradients(u, t)[0]
        ux = tf.gradients(u, x)[0]
        uy = tf.gradients(u, y)[0]

        uxx = tf.gradients(ux, x)[0]
        uyy = tf.gradients(uy, y)[0]

        return ut - k*(uxx + uyy)

    def callback(self, loss1, loss2, loss3, loss4, loss5):
        print('Loss IB data:', loss1, ', Loss CNN:', loss2, ', Loss PDE:', loss3, 'periodic Loss:', loss4, 'Total Loss:', loss5)

    def train(self):
        tf_dict = {self.xp:self.x,self.yp:self.y,self.tp:self.t, self.xgp: self.xgrid, self.ygp: self.ygrid, self.tgp: self.tgrid, self.axp:self.ax,self.ayp:self.ay,self.atp:self.at,self.up:self.u,
            self.x_lb: x_lb[:,0:1],
            self.y_lb: x_lb[:,1:2],
            self.t_lb: x_lb[:,2:3],

            self.x_ub: x_ub[:,0:1],
            self.y_ub: x_ub[:,1:2],
            self.t_ub: x_ub[:,2:3],

            self.x_lb_y: y_lb[:,0:1],
            self.y_lb_y: y_lb[:,1:2],
            self.t_lb_y: y_lb[:,2:3],

            self.x_ub_y: y_ub[:,0:1],
            self.y_ub_y: y_ub[:,1:2],
            self.t_ub_y: y_ub[:,2:3]}

        self.optimizer.minimize(self.sess, feed_dict=tf_dict,fetches = [self.loss_ib, self.lossgrid,  self.loss_pde, self.loss_per, self.loss], loss_callback = self.callback)


    def predict(self, test):
        return self.sess.run(self.uhat, {self.xp:test[:,0:1],self.yp:test[:,1:2],self.tp:test[:,2:3]})

# =========================
# TRAIN
# =========================
layers = [3, 128, 128, 128, 128, 1]

model = PINN(x_train, u_train, X_star, colloc, ub, lb, layers)

start_time = time.time()
model.train()
print("Training time:", time.time()-start_time)

# =========================
# PREDICTION
# =========================
u_pred = model.predict(X_star)

pd.DataFrame(u_pred).to_csv('//home//naman/ConvolutionPINN//heat2d_cnnpinn_per_new.csv', index=False)