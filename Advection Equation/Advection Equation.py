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
alpha = 30
# dt = 0.005
# dx = 0.01
Nt = 501
Nx = 101

x = np.linspace(0, 2*np.pi, Nx)
t = np.linspace(0, 1, Nt)
X,T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

xt0 = np.hstack((X[0:1, :].T, T[0:1, :].T))
x_train = xt0

ut0 = np.sin(xt0[:, 0:1])

u_train = ut0
lb = X_star.min(0)
ub = X_star.max(0)
colloc = lb + (ub - lb) * lhs(2, N_f)


x = np.linspace(0, 2*np.pi, Nx)
t = np.linspace(0, 1, Nt)
dx = x[1]-x[0]
dt = t[1]-t[0]
x = np.append(x, 0)
x = np.insert(x, 0, 2*np.pi)
X,T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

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
		self.W_conv = tf.Variable(np.array([[-alpha*dt/dx, -1+alpha*dt/dx, 0]], dtype = np.float32))
		self.W_conv = tf.reshape(self.W_conv, [3, 1, 1])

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
		# self.pde_res1 = self.pde_reg(self.xgp, self.tgp)
		self.pde_res2 = self.pde_reg(self.axp, self.atp)
		self.ugrid = self.neunet(self.xgp, self.tgp)
		self.lossib = tf.reduce_mean(tf.square(self.uhat-self.up))
		self.losspde = tf.reduce_mean(tf.square(self.pde_res2))
		self.finite_diff = []
		self.ugridmat = tf.reshape(self.ugrid, [Nt, Nx+2])
		self.lossgrid = 0
		for n in range(Nt-1):
			Tn = tf.reshape(self.ugridmat[n], [1, Nx+2, 1])
			conv = tf.squeeze(tf.nn.conv1d(Tn, self.W_conv, stride = 1, padding = 'VALID'), axis = 2)
			error = self.ugridmat[n+1][1:Nx+1]+conv
			self.finite_diff.append(tf.reshape(error, [-1]))
			self.lossgrid = self.lossgrid+tf.reduce_mean(tf.square(error))
		self.loss = self.lossib+0.02*self.losspde+self.lossgrid
		self.finite_diff = tf.concat(self.finite_diff, axis=0)
		self.optimizer = tf.contrib.opt.ScipyOptimizerInterface(self.loss, method = 'L-BFGS-B', options = {'maxiter': 2000, 'maxfun': 50000, 'maxcor': 50, 'maxls': 50, 'ftol' :1.0 * np.finfo(float).eps})
		self.optimizer_adam = tf.train.AdamOptimizer(learning_rate=10**-6).minimize(self.loss)
		self.Psi = self.weights+self.biases
		self.setup_ntk()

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
		u = self.neural_net(tf.concat([x, t],1), self.weights, self.biases)
		return u

	def pde_reg(self, x, t):
		u = self.neunet(x,t)
		dut = tf.gradients(u, t)[0]
		dux = tf.gradients(u, x)[0]
		f = dut+alpha*dux
		return f

	def callback(self, loss1, loss2, loss3, loss4):
		print('Loss IB data:', loss1, ', Loss CNN:', loss2, ', Loss PDE:', loss3, 'Total Loss:', loss4)

	def train(self):
		tf_dict = {self.xp: self.x, self.tp: self.t, self.xgp: self.xgrid, self.tgp: self.tgrid, self.up: self.u, self.axp: self.ax, self.atp: self.at}
		self.optimizer.minimize(self.sess, feed_dict = tf_dict, fetches = [self.lossib, self.lossgrid, self.losspde, self.loss], loss_callback = self.callback)
		# print("Epoch:", epoch+1, "Total Loss:", epoch_loss, "Loss1:", epoch_loss1, "Loss2:", epoch_loss2)

	def train_adam(self, epochs):
		tf_dict = {self.xp: self.x, self.tp: self.t, self.xgp: self.xgrid, self.tgp: self.tgrid, self.up: self.u, self.axp: self.ax, self.atp: self.at}
		for epoch in range(epochs):
			_, epoch_loss, epoch_loss1, epoch_loss2, epoch_loss3 = self.sess.run([self.optimizer_adam, self.loss, self.lossib, self.lossgrid, self.losspde], feed_dict = tf_dict)
			print("Epoch:", epoch+1, "Total Loss:", epoch_loss, "Loss IB data:", epoch_loss1, "CNN Loss:", epoch_loss2, 'PDE Loss:', epoch_loss3)
	
	def predict(self, test):
		u_star = self.sess.run(self.uhat, {self.xp: test[:,0:1], self.tp: test[:,1:2]})
		return u_star

# layers = [2, 1024, 1]
layers = [2, 64, 64, 64,  1]

model = PINN(x_train, u_train, X_star, colloc, lb, ub, layers)
start = time.time()
model.train_adam(5000)
elapsed = time.time()-start
print('Training time: %.4f' % elapsed)
ntk_data = model.get_ntk_matrices()
start_time = time.time()
elapsed = time.time()-start
print('Training time: %.4f' % elapsed)# model.train()

x = np.linspace(0, 2*np.pi, Nx)
t = np.linspace(0, 1, Nt)
X,T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
u_pred = model.predict(X_star)
pd.DataFrame(u_pred).to_csv('//home//naman/ConvolutionPINN//convectionpdecnn.csv', index = False)