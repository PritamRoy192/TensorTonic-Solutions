import numpy as np
def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    # Write code here

    V_new = np.asarray(values, dtype = float)
    T_new = np.asarray(transitions, dtype = float)
    R_new = np.asarray(rewards, dtype = float)


    v_1 = T_new@V_new

    Q = R_new + gamma*v_1

    return np.max(Q, axis = 1).tolist()
    
    