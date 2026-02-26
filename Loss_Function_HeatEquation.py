import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

#Define the PDE operator
def p_operator(u, nu=0.01):
    u_t = tf.gradients(u, [u])[0]
    u_x = tf.gradients(u, [u])[1]
    u_xx = tf.gradients(u_x, [u])[0]
    return u_t - nu * u_xx

#Define the exact solution for the heat equation
def heat_exact_solution(x, t, nu=0.01):
    return np.exp(-nu * np.pi**2 * t) * np.sin(np.pi * x)

#Generate training data
np.random.seed(42)
x = np.linspace(-1, 1, 100)[:, None]
t = np.linspace(0, 1, 100)[:, None]
X, T = np.meshgrid(x, t)
x_train = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
u_exact = heat_exact_solution(X, T)
u_train = u_exact.flatten()[:, None]

#Define the PINN model
class PINN(tf.keras.Model):
    def __init__(self):
        super(PINN, self).__init__()
        self.hidden_layers = [tf.keras.layers.Dense(100, activation="tanh") for _ in range(5)]
        self.output_layer = tf.keras.layers.Dense(1)

    def call(self, inputs):
        x = inputs
        for layer in self.hidden_layers:
            x = layer(x)
        return self.output_layer(x)

#Define the loss function
def compute_loss(model, x_train, u_train, nu=0.01):
    x, t = tf.convert_to_tensor(x_train[:, 0:1], dtype=tf.float32), tf.convert_to_tensor(x_train[:, 1:2], dtype=tf.float32)

    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x)
        tape.watch(t)
        u_pred = model(tf.concat([x, t], axis=1))

        #PDE residual term
        u_x = tape.gradient(u_pred, x)
        u_xx = tape.gradient(u_x, x)
        u_t = tape.gradient(u_pred, t)

        residual = u_t - nu * u_xx
        pde_residual_loss = tf.reduce_sum(tf.abs(residual))

        #Start Sobolev
        x_reshaped = tf.reshape(x, T.shape)
        t_reshaped = tf.reshape(t, T.shape)

        # Calculate u_x_exact using the reshaped x and t
        u_x_exact = np.pi * np.exp(-nu * np.pi**2 * T) * np.cos(np.pi * x_reshaped)
        u_xx_exact = -np.pi**2 * np.exp(-nu * np.pi**2 * T) * np.sin(np.pi * x_reshaped)
        u_t_exact = -np.pi**2*nu * np.exp(-nu * np.pi**2 * t_reshaped) * np.sin(np.pi * x_reshaped)

        # Flatten u_x_exact to match the shape of u_x
        u_x_exact = u_x_exact.flatten()[:, None]
        u_xx_exact = u_xx_exact.flatten()[:, None]
        u_t_exact = u_t_exact.flatten()[:, None]

        #sobolev_loss = tf.reduce_sum(tf.square(u_x - u_x_exact))
        sobolev_loss = tf.reduce_sum(tf.square(u_x - u_x_exact)) + tf.reduce_sum(tf.square(u_xx - u_xx_exact)) + tf.reduce_sum(tf.square(u_t - u_t_exact))
        #End Sobolev


        #Initial condition term
        u_init_pred = model(tf.concat([x, tf.zeros_like(t)], axis=1))

        initial_condition_indices = tf.where(tf.equal(t, 0))[:, 0]
        u_init_pred_at_t0 = tf.gather(u_init_pred, initial_condition_indices)
        initial_condition_loss = tf.reduce_sum(tf.abs(u_init_pred_at_t0 - tf.gather(tf.cast(u_train, tf.float32), initial_condition_indices)))

        #Boundary condition term
        boundary_indices_left = tf.where(tf.equal(x_train[:, 0], -1))[:, 0]
        boundary_indices_right = tf.where(tf.equal(x_train[:, 0], 1))[:, 0]

        u_boundary_pred_left = model(tf.concat([tf.ones_like(tf.gather(t, boundary_indices_left)) * -1, tf.gather(t, boundary_indices_left)], axis=1))
        u_boundary_pred_right = model(tf.concat([tf.ones_like(tf.gather(t, boundary_indices_right)) * 1, tf.gather(t, boundary_indices_right)], axis=1))

        boundary_condition_loss = tf.reduce_sum(tf.abs(u_boundary_pred_left - tf.cast(tf.gather(u_train, boundary_indices_left), tf.float32))) + \
                                  tf.reduce_sum(tf.abs(u_boundary_pred_right - tf.cast(tf.gather(u_train, boundary_indices_right), tf.float32)))

        #Calculate total loss
        total_loss = pde_residual_loss + initial_condition_loss + boundary_condition_loss

        gradients = tape.gradient(total_loss, model.trainable_variables)
        del tape

    #Return loss and gradients
    return total_loss, gradients


#Training loop
pinn = PINN()
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

n_epochs = 500
losses = []
errors_at_epochs = []

for epoch in range(n_epochs):
    #Get loss and gradients
    loss, grads = compute_loss(pinn, x_train, u_train, nu=0.01)

    #Apply gradients
    optimizer.apply_gradients(zip(grads, pinn.trainable_variables))

    #losses.append(loss.numpy())
    if epoch % 25 == 0:
        losses.append(loss.numpy())

        u_pinn = pinn(x_train).numpy().reshape(X.shape)
        # Compute the error between exact solution and PINN solution
        error_vector = u_exact - u_pinn
        errors_at_epochs.append(error_vector.flatten())

        print(f"Epoch {epoch}, Loss: {loss.numpy()}")

print(f"Final Epoch {n_epochs}, Loss: {loss.numpy()}")
#Evaluate PINN solution
x_test = x_train
u_pinn = pinn(x_test).numpy().reshape(X.shape)

# Create the figure and specify the grid layout
fig, ax = plt.subplots(1, 3, figsize=(18, 5))  # 2x2 grid layout


# Exact solution plot
im0 = ax[0].imshow(u_exact, extent=[-1, 1, 0, 1], origin='lower', aspect='auto', cmap='viridis')
ax[0].set_title("Exact Solution")
ax[0].set_xlabel("x")
ax[0].set_ylabel("t")
plt.colorbar(im0, ax=ax[0])

# PINN solution plot
im1 = ax[1].imshow(u_pinn, extent=[-1, 1, 0, 1], origin='lower', aspect='auto', cmap='viridis')
ax[1].set_title("PINN Solution")
ax[1].set_xlabel("x")
ax[1].set_ylabel("t")
plt.colorbar(im1, ax=ax[1])

# Error plot
error = np.abs(u_exact - u_pinn)
im2 = ax[2].imshow(error, extent=[-1, 1, 0, 1], origin='lower', aspect='auto', cmap='magma')
ax[2].set_title("Absolute Error")
ax[2].set_xlabel("x")
ax[2].set_ylabel("t")
plt.colorbar(im2, ax=ax[2])

# Convergence of Loss Over Epochs plot (bottom)
#ax3 = ax[3]  # Fourth graph spans all columns in the third row
#ax3.set_title("Convergence of Loss Over Epochs")
#ax3.set_xlabel("Epoch")
#ax3.set_ylabel("Loss")
#ax3.plot(epochs_to_plot, losses, marker='o', linestyle='-', color='r', label='Loss')
#ax3.grid(True)

plt.show()