import numpy as np 
from stable_baselines3 import PPO 
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from pomdp_env import NepalDisasterEnv
import geopandas as gpd

def get_hazard_data():
    # Extract based hazard probabilities from the Zenodo dataset
    base_path = "LandslideInventory_FarWesternNepal/"
    aoi = gpd.read_file(base_path + "LandslideInventory_FarWesternNepal_AOI.shp")
    points_dated = gpd.read_file(base_path + "LandslideInventory_FarWesternNepal_Points_Dated1992_2018.shp") 

    minx, miny, maxx, maxy = aoi.total_bounds
    counts, _, _ = np.histogram2d(points_dated.geometry.x, points_dated.geometry.y,
                                    bins= 5, range = [[minx, maxx], [miny, maxy]])
    
    normalized_hazards = (counts.flatten()/counts.max()) * 0.24 + 0.01
    return normalized_hazards

def greedy_heuristic_agent(env, episodes=50):
    # Naive baseline agent. Always deploys to zone with highest reported damage
    # Does not understand -1.0 communication silence signal

    total_rewards = []
    for _ in range(episodes):
        obs, _ = env.reset()
        episode_reward= 0
        done = False

        while not done:
            # Greedy choice picks the zone with max reported value
            # -1.0 is less than 0, so it'll ignore the silence zones
            action = np.argmax(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    return np.mean(total_rewards), np.std(total_rewards)

def silence_aware_greedy_agent(env, episodes=50):
    # Same as greedy, but treats -1.0 (communication silence) as maximum severity (1.0)
    total_rewards = []
    for _ in range(episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = np.argmax(np.where(obs < 0, 1.0, obs))
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        total_rewards.append(episode_reward)

    return np.mean(total_rewards), np.std(total_rewards)

if __name__ == "__main__":
    print("Loading geographic hazard data...")
    real_hazards = get_hazard_data()

    #Initialize environment
    env = NepalDisasterEnv(grid_size=5, base_hazard=real_hazards)

    #Heuristic Baseline Evaluation
    print("\n--- RUNNING HEURISTIC BASELINE ---")
    greedy_mean, greedy_std = greedy_heuristic_agent(env)
    print(f"Greedy Agent Mean Reward: {greedy_mean:.2f} +/- {greedy_std:.2f}")

    #Training the RL agent
    print("\n--- TRAINING PPO AGENT ---")
    model = PPO("MlpPolicy", env, verbose =0, learning_rate = 0.0005)

    model.learn(total_timesteps=200000)

    print("\n--- EVALUATING TRAINED PPO AGENT ---")
    rl_mean, rl_std = evaluate_policy(model, env, n_eval_episodes=50)
    print(f"RL Agent Mean Reward: {rl_mean:.2f} +/- {rl_std:.2f}")

    model.save("output/ppo_nepal_rescue_agent")
    print("\nModel saved to output/ppo_nepal_rescue_agent")

