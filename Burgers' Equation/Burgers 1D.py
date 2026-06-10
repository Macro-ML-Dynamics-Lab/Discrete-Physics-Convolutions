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
eps = 0
# dt = 0.005
# dx = 0.01
# x = np.arange(0, 2*pi+dx, dx)
# t = np.arange(0, 1+dt, dt)
Nt = 64
Nx = 64
x = np.linspace(-1, 1, Nx)
t = np.linspace(0, 1, Nt)
dx = x[1]-x[0]
dt = t[1]-t[0]
X, T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

xt0 = np.hstack((X[0:1, :].T, T[0:1, :].T))
tx0 = np.hstack((X[:, 0:1], T[:, 0:1]))
txL = np.hstack((X[:, -1:], T[:, -1:]))

# xt0 = np.hstack((X[:, 0:1], T[:, 0:1]))
# tx0 = np.hstack((X[0:1, :].T, T[0:1, :].T))
# txL = np.hstack((X[-1:, :].T, T[-1:, :].T))

x_train = np.vstack([xt0, tx0, txL])

ut0 = -np.sin(pi*xt0[:, 0:1])
ux0 = np.zeros_like(tx0[:, 0:1])
uxL = np.zeros_like(txL[:, 0:1])

u_train = np.vstack([ut0, ux0, uxL])


lb = X_star.min(0)
ub = X_star.max(0)
colloc = lb + (ub - lb) * lhs(2, N_f)

se = 1234


class PINN:
	def __init__(self, x_train, u_train, mesh, colloc, ub, lb, layers):
		self.x = x_train[:, 0:1]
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
		self.W_conv = tf.Variable(np.array([0, -1, 0], dtype = np.float32))
		self.W_conv = tf.reshape(self.W_conv, [3, 1, 1])
		self.W2_conv = tf.Variable(np.array([-dt/(4*dx), 0, dt/(4*dx)], dtype = np.float32))
		self.W2_conv = tf.reshape(self.W2_conv, [3, 1, 1])
		self.W3_conv = tf.Variable(np.array([-dt/(4*dx), dt/(2*dx), -dt/(4*dx)], dtype = np.float32))
		self.W3_conv = tf.reshape(self.W3_conv, [3, 1, 1])
		# self.W_conv = tf.Variable(np.array([[-eps/dx, -1/dt+2*eps/dx, -eps/dx],[0, dx/dt, 0]], dtype = np.float32))
		# self.W_conv = tf.reshape(self.W_conv, [2, 3, 1, 1])
		# self.W2_conv = tf.Variable(np.array([[-1/(4), 0, 1/(4)],[0, 0, 0]], dtype = np.float32))
		# self.W2_conv = tf.reshape(self.W2_conv, [2, 3, 1, 1])
		# self.W3_conv = tf.Variable(np.array([[-1/(4), 1/(2), -1/(4)], [0, 0, 0]], dtype = np.float32))
		# self.W3_conv = tf.reshape(self.W3_conv, [2, 3, 1, 1])

		self.sess = tf.Session(config=tf.ConfigProto(allow_soft_placement=True, log_device_placement=True))
		self.learning_rate = tf.placeholder(tf.float32, shape=[])

		self.xp = tf.placeholder(tf.float32, shape = [None, self.x.shape[1]])
		self.tp = tf.placeholder(tf.float32, shape = [None, self.t.shape[1]])
		self.xgp = tf.placeholder(tf.float32, shape = [None, self.xgrid.shape[1]])
		self.tgp = tf.placeholder(tf.float32, shape = [None, self.tgrid.shape[1]])
		self.axp = tf.placeholder(tf.float32, shape = [None, self.ax.shape[1]])
		self.atp = tf.placeholder(tf.float32, shape = [None, self.at.shape[1]])
		self.up = tf.placeholder(tf.float32, shape = [None, self.u.shape[1]])

		self.uhat = self.neunet(self.xp, self. tp)
		self.pde_res = self.pde_reg(self.xgp, self.tgp)
		self.lossib = tf.reduce_mean(tf.square(self.uhat-self.up))
		self.losspde = tf.reduce_mean(tf.square(self.pde_res))

		self.ugrid = self.neunet(self.xgp, self.tgp)
		self.ugridmat = tf.reshape(self.ugrid, [Nt, Nx])
		self.lossgrid = 0
		for n in range(Nt-1):
			Tk = tf.reshape(self.ugridmat[n], [1, Nx, 1])
			Tk2 = tf.reshape(tf.square(self.ugridmat[n]), [1, Nx, 1])
			Tk3 = tf.reshape(tf.abs(self.ugridmat[n])*self.ugridmat[n], [1, Nx, 1])
			conv1 = tf.squeeze(tf.nn.conv1d(Tk, self.W_conv, stride = 1, padding = 'VALID'), axis = 2)
			conv2 = tf.squeeze(tf.nn.conv1d(Tk2, self.W2_conv, stride = 1, padding = 'VALID'), axis = 2)
			conv3 = tf.squeeze(tf.nn.conv1d(Tk3, self.W3_conv, stride = 1, padding = 'VALID'), axis = 2)
			error = self.ugridmat[n+1][1:Nx-1]+conv1+conv2+conv3
			self.lossgrid = self.lossgrid+tf.reduce_mean(tf.square(error))

		self.loss = self.lossib+self.lossgrid+self.losspde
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
		Y = Z
		return Y

	def neunet(self, x, t):
		u = self.neural_net(tf.concat([x,t],1), self.weights, self.biases)
		return u

	def pde_reg(self, x, t):
		u = self.neunet(x,t)
		dut = tf.gradients(u, t)[0]
		dux = tf.gradients(u, x)[0]
		# duxx = tf.gradients(dux, x)[0]
		du2x = tf.gradients(u**2, x)[0]
		f = dut+1/2*du2x#-eps*duxx
		return f
	
	def callback(self, loss1, loss2, loss3, loss4):
		print('Loss IB data:', loss1, ', Loss CNN:', loss2, ', Loss PDE:', loss3, 'Total Loss:', loss4)

	def train(self):
		tf_dict = {self.xp: self.x, self.tp: self.t, self.xgp: self.xgrid, self.tgp: self.tgrid, self.up: self.u, self.axp: self.ax, self.atp: self.at}
		self.optimizer.minimize(self.sess, feed_dict = tf_dict, fetches = [self.lossib, self.lossgrid, self.losspde, self.loss], loss_callback = self.callback)
		# print("Epoch:", epoch+1, "Total Loss:", epoch_loss, "Loss1:", epoch_loss1, "Loss2:", epoch_loss2)

	def train_adam(self, lr, epochs):
		tf_dict = {self.xp: self.x, self.tp: self.t, self.xgp: self.xgrid, self.tgp: self.tgrid, self.up: self.u, self.axp: self.ax, self.atp: self.at, self.learning_rate: lr}
		for epoch in range(epochs):
			_, epoch_loss, epoch_loss1, epoch_loss2, epoch_loss3 = self.sess.run([self.optimizer_Adam, self.loss_adam, self.lossib, self.lossgrid, self.losspde], feed_dict = tf_dict)
			print("Epoch:", epoch+1, "Total Loss:", epoch_loss, "Loss IB data:", epoch_loss1, "CNN Loss:", epoch_loss2, 'PDE Loss:', epoch_loss3)

	def predict(self, test):
		u_star = self.sess.run(self.uhat, {self.xp: test[:,0:1], self.tp: test[:,1:2]})
		return u_star

layers = [2, 128, 128, 128, 128, 128, 128, 1]
# layers = [2, 60, 60, 60, 60, 60, 60,  1]
# layers = [2, 64, 64, 64, 128, 128, 128, 128, 128, 1]

model = PINN(x_train, u_train, X_star, colloc, lb, ub, layers)
# full_H, diag_H = model.evaluate_hessian()
# eigenvalues, eigenvectors, H_sym = model.evaluate_hessian_eigenvalues()
# eigenvalues, eigenvectors = model.plot_hessian_eigenvalues()
start_time = time.time()

#*************************************************************
# For PINN+CNN
#*************************************************************
# epochs = [15000, 15000, 20000]
# learning_rates = [0.001, 0.0001, 0.00001]
# start_time = time.time()
# for i in range(len(epochs)):
# 	print(20*'*')
# 	print(f"Training with learning rate: {learning_rates[i]}")
# 	print(20*'*')
# 	model.train_adam(lr=learning_rates[i], epochs = epochs[i])
# 	print('Training time with learning rate', learning_rates[i])
model.train()
#*************************************************************
##############################################################
#*************************************************************
#For CNN Only
#*************************************************************
# epochs = [10000, 15000, 15000, 25000, 50000]
# learning_rates = [0.001, 0.0005, 0.0001, 0.00001, 0.000001]
# start_time = time.time()
# for i in range(len(epochs)):
# 	print(20*'*')
# 	print(f"Training with learning rate: {learning_rates[i]}")
# 	print(20*'*')
# 	model.train_adam(lr=learning_rates[i], epochs = epochs[i])
# 	print('Training time with learning rate', learning_rates[i])
# model.train()
#*************************************************************
elapsed = time.time() - start_time
print('Training time: %.4f' % elapsed)
m = 481
n = 256
x = np.linspace(-1, 1, n)
t = np.linspace(0, 1, m)
dx = x[1]-x[0]
dt = t[1]-t[0]
X,T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
u_pred = model.predict(X_star)
pd.DataFrame(u_pred).to_csv('//home//naman/ConvolutionPINN//burgerpde.csv', index = False)
x = np.linspace(-1, 1, 256)
t = np.linspace(0, 1, 100)
X,T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
u_pred = model.predict(X_star)
pd.DataFrame(u_pred.reshape(100, 256)).to_csv('//home//naman/ConvolutionPINN//burgerpdecoarse.csv', index = False)