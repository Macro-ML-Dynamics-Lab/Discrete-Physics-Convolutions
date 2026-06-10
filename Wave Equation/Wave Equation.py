# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "2"  # Use GPU 2, change to "1" if you prefer
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'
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
se = 1234
np.random.seed(se)
tf.set_random_seed(se)
pi = np.pi
N_f = 20000
m = 560
n = 250
x = np.linspace(0, 1, n)
t = np.linspace(0, 1, m)
dx = x[1]-x[0]
dt = t[1]-t[0]
X,T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

xt0 = np.hstack((X[0:1, :].T, T[0:1, :].T))
tx0 = np.hstack((X[:, 0:1], T[:, 0:1]))
txL = np.hstack((X[:, -1:], T[:, -1:]))

x_train = np.vstack([xt0, tx0, txL])

ut0 = np.sin(pi*xt0[:, 0:1])+ 0.5*np.sin(4*pi*xt0[:, 0:1])
ux0 = np.zeros_like(tx0[:,0:1])
uxL = np.zeros_like(txL[:, 0:1])

u_train = np.vstack([ut0, ux0, uxL])


lb = X_star.min(0)
ub = X_star.max(0)
colloc = lb + (ub - lb) * lhs(2, N_f)



class PINN:
	def __init__(self, x_train, u_train, mesh, colloc, ub, lb, layers):
		self.x = x_train[:, 0:1]
		self.xt0 = x_train[:, 0:1][:n]
		self.tt0 = x_train[:, 1:2][:n]
		self.t = x_train[:, 1:2]
		self.ax = colloc[:, 0:1]
		self.at = colloc[:, 1:2]
		self.xgrid = mesh[:, 0:1]
		self.tgrid = mesh[:, 1:2]
		self.ub = ub
		self.lb = lb
		self.u = u_train

		self.layers = layers

		self.weights, self.biases = self.initialise_network(layers)
		self.W_conv1 = tf.Variable(np.array([0, 1, 0], dtype = np.float32))
		self.W_conv2 = tf.Variable(np.array([-4*dt**2/dx**2, 8*dt**2/dx**2-2, -4*dt**2/dx**2], dtype = np.float32))
		self.W_conv1 = tf.reshape(self.W_conv1, [3, 1, 1])
		self.W_conv2 = tf.reshape(self.W_conv2, [3, 1, 1])
		self.W_conv3 = tf.Variable(np.array([-2*dt**2/dx**2, 4*dt**2/dx**2-1, -2*dt**2/dx**2], dtype = np.float32))
		self.W_conv3 = tf.reshape(self.W_conv3, [3, 1, 1])

		self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True, log_device_placement=True))
		self.learning_rate = tf.placeholder(tf.float32, shape=[])

		self.xp = tf.placeholder(tf.float32, shape = [None, self.x.shape[1]])
		self.tp = tf.placeholder(tf.float32, shape = [None, self.t.shape[1]])
		self.xt0p = tf.placeholder(tf.float32, shape = [None, self.xt0.shape[1]])
		self.tt0p = tf.placeholder(tf.float32, shape = [None, self.tt0.shape[1]])
		self.xgp = tf.placeholder(tf.float32, shape = [None, self.xgrid.shape[1]])
		self.tgp = tf.placeholder(tf.float32, shape = [None, self.tgrid.shape[1]])
		self.axp = tf.placeholder(tf.float32, shape = [None, self.ax.shape[1]])
		self.atp = tf.placeholder(tf.float32, shape = [None, self.at.shape[1]])
		self.up = tf.placeholder(tf.float32, shape = [None, self.u.shape[1]])

		self.uhat = self.neunet(self.xp, self. tp)
		self.pde_res2 = self.pde_reg(self.xt0p, self.tt0p)
		self.neumann = self.pde_res2[1]
		self.pde_res2 = self.pde_reg(self.axp, self.atp)
		self.pde = self.pde_res2[0]
		self.lossib = tf.reduce_mean(tf.square(self.uhat-self.up))
		self.losspde = tf.reduce_mean(tf.square(self.pde))#+tf.reduce_mean(tf.square(self.pde_res2))
		self.lossgrid = 0
		self.ugrid = self.neunet(self.xgp, self.tgp)
		self.ugridmat = tf.reshape(self.ugrid, [m, n])
		for j in range(m-1):
			Tk = tf.reshape(self.ugridmat[n], [1, n, 1])
			if j == 0:
				conv = tf.squeeze(tf.nn.conv1d(Tk, self.W_conv3, stride = 1, padding = 'VALID'), axis = 2)
				error = self.ugridmat[j+1][1:n-1]+conv
				self.lossgrid = self.lossgrid+tf.reduce_mean(tf.square(error))
			else:
				Tk1 = tf.reshape(self.ugridmat[j-1], [1, n, 1])
				conv1 = tf.squeeze(tf.nn.conv1d(Tk, self.W_conv2, stride = 1, padding = 'VALID'), axis = 2)
				conv2 = tf.squeeze(tf.nn.conv1d(Tk1, self.W_conv1, stride = 1, padding = 'VALID'), axis = 2)
				error = self.ugridmat[j+1][1:n-1]+conv1+conv2
				self.lossgrid = self.lossgrid+tf.reduce_mean(tf.square((dx/dt)**2*error))
		self.loss = self.lossib+self.lossgrid+2*10**-3*self.losspde+2*10**-3*tf.reduce_mean(tf.square(self.neumann))

		self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss, method = 'L-BFGS-B', options = {'maxiter': 20000, 'maxfun': 50000, 'maxcor': 50, 'maxls': 50, 'ftol' :1.0 * np.finfo(float).eps})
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
		Y = 2*tf.tanh(Z)
		return Y

	def neunet(self, x, t):
		u = self.neural_net(tf.concat([x,t],1), self.weights, self.biases)
		return u#-tf.sin(pi*x)+(t)*(x-1)*(x+1)*u

	def pde_reg(self, x, t):
		u = self.neunet(x,t)
		dut = tf.gradients(u, t)[0]
		dutt = tf.gradients(dut, t)[0]
		dux = tf.gradients(u, x)[0]
		duxx = tf.gradients(dux, x)[0]
		f = dutt-4*duxx
		return f, dut
	
	def callback(self, loss1, loss2, loss3, loss4):
		print('Loss IB data:', loss1, ', Loss CNN:', loss2, ', Loss PDE:', loss3, 'Total Loss:', loss4)

	def train(self):
		tf_dict = {self.xp: self.x, self.tp: self.t, self.xgp: self.xgrid, self.tgp: self.tgrid, self.up: self.u, self.axp: self.ax, self.atp: self.at, self.xt0p: self.xt0, self.tt0p: self.tt0}
		self.optimizer.minimize(self.sess, feed_dict = tf_dict, fetches = [self.lossib, self.lossgrid, self.losspde, self.loss], loss_callback = self.callback)

	def train_adam(self, lr, epochs):
		tf_dict = {self.xp: self.x, self.tp: self.t, self.xgp: self.xgrid, self.tgp: self.tgrid, self.up: self.u, self.axp: self.ax, self.atp: self.at, self.learning_rate: lr}
		for epoch in range(epochs):
			_, epoch_loss, epoch_loss1, epoch_loss2, epoch_loss3 = self.sess.run([self.optimizer_Adam, self.loss_adam, self.lossib, self.lossgrid, self.losspde], feed_dict = tf_dict)
			print("Epoch:", epoch+1, "Total Loss:", epoch_loss, "Loss IB data:", epoch_loss1, "CNN Loss:", epoch_loss2, 'PDE Loss:', epoch_loss3)

	def predict(self, test):
		u_star = self.sess.run(self.uhat, {self.xp: test[:,0:1], self.tp: test[:,1:2]})
		return u_star

layers = [2, 64, 64, 64, 64, 64, 64,  1]

model = PINN(x_train, u_train, X_star, colloc, lb, ub, layers)
start_time = time.time()

model.train()

elapsed = time.time() - start_time
print('Training time: %.4f' % elapsed)
m = 560
n = 250
x = np.linspace(0, 1, n)
t = np.linspace(0, 1, m)
dx = x[1]-x[0]
dt = t[1]-t[0]
X,T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
u_pred = model.predict(X_star)
pd.DataFrame(u_pred).to_csv('//home//naman/ConvolutionPINN//wavecnnpde.csv', index = False)
