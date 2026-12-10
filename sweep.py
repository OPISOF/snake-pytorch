import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import pandas
import pygad
import tomlkit
import tomllib as toml
from matplotlib import use as matplotlib_use

import snake

MAX_WORKERS = 4


PARAMETER_NAMES = [
    "inner_layer",
    "trainer_gamma",
    "learning_rate",
    "exploration_games",
    "survival_reward",
    "death_reward",
    "eating_reward",
    "step_limit",
    "games_after_exploration",
    "seed",
]


class Config:
    def __init__(self):
        with open("config.toml", "rb") as file:
            self.default = toml.load(file)

    def build_sweep(self):
        with open("runs.toml", "rb") as file:
            self.sweep = toml.load(file)

        self.configs = []

        seeds = self.sweep["seed"]

        for seed in seeds:
            for config_name in self.sweep:
                if config_name != "seed":
                    experiment_config = self.sweep[config_name].copy()
                    experiment_config = self.merge_with_defaults(
                        experiment_config, seed
                    )
                    experiment_config["config_name"] = config_name
                    self.configs.append(experiment_config)

    def build_verification(self, experiment_dir, ga_parameters):
        stats = pandas.read_csv(f"{experiment_dir}/stats.csv")
        mean_score_column = stats["mean_score (last 100 games)"].to_dict()
        best_solutions = sorted(mean_score_column.items(), key=lambda x: x[1])[-5:]
        stats = stats.to_dict()
        seeds = ga_parameters["seeds"]

        self.configs = []
        for row_number, max_score in best_solutions:
            for seed in seeds:
                config = {}
                for key, value in stats.items():
                    if key in PARAMETER_NAMES:
                        config[key] = value[row_number]
                    elif key == "name":
                        config["config_name"] = value[row_number].split("_seed")[0]
                config = self.merge_with_defaults(config)
                config["seed"] = seed
                self.configs.append(config)

    def merge_with_defaults(self, experiment_config, seed=None):
        if seed is not None:
            experiment_config["seed"] = seed

        for key in self.default:
            if key not in experiment_config:
                experiment_config[key] = self.default[key]

        snake.get_limit_games(experiment_config)

        return experiment_config


class ResultsLog:
    def __init__(self, experiment_dir):

        self.filename = f"{experiment_dir}/stats.csv"
        path = Path(self.filename)

        if not path.exists():
            with open(self.filename, "a", newline="") as csvfile:
                fieldnames = (
                    ["name"]
                    + PARAMETER_NAMES
                    + ["max score", "mean_score (last 100 games)"]
                )

                writer = csv.writer(csvfile)
                writer.writerow(fieldnames)

    def add(self, stats, file_name, config):
        parameters = [config[key] for key in PARAMETER_NAMES]

        with open(self.filename, "a", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([file_name] + parameters + stats)


class GeneticAlgorithm:
    def __init__(self):
        with open("ga.toml", "rb") as file:
            self.ga_parameters = toml.load(file)

        self.gene_space = [
            [64, 128, 256, 512, 1024],  # inner_layer
            {"low": 0.9, "high": 1},  # trainer_gamma
            {"low": 10 ** (-5), "high": 10 ** (-3)},  # learning_rate
            {"low": 100, "high": 2000},  # exploration_games
            [0, 0.01],  # survival_reward
        ]

        self.gene_type = [int, float, float, int, float]

        self.num_genes = len(self.gene_space)

        self.parent_selection_type = "tournament"

        self.crossover_type = "uniform"

        self.mutation_type = "adaptive"
        self.mutation_num_genes = (2, 1)

        self.config = Config()
        self.run_paths = snake.RunPaths("GA")
        self.results = ResultsLog(self.run_paths.experiment_dir)

        self.verification_paths = snake.RunPaths(
            "verification", parent_dir=self.run_paths.experiment_dir
        )

    def score_parameters(self, ga_instance, solution, solution_idx):
        parameters = {
            "inner_layer": solution[0],
            "trainer_gamma": round(solution[1], 3),
            "learning_rate": float(f"{solution[2]:.3g}"),
            "exploration_games": solution[3],
            "survival_reward": solution[4],
        }

        run_config = self.config.merge_with_defaults(parameters)
        stats = run_experiment(
            run_config,
            self.results,
            self.run_paths,
            solution_idx,
            generation=ga_instance.generations_completed,
        )
        fitness = stats[1]

        return fitness

    def on_generation(self, ga_instance):
        print(f"Generations completed: {ga_instance.generations_completed}")

    def check_best_solutions(self):
        self.config.build_verification(
            self.run_paths.experiment_dir, self.ga_parameters
        )

        processes = min(len(self.config.configs), MAX_WORKERS)
        jobs = []
        run_number = 0
        results = ResultsLog(self.verification_paths.experiment_dir)

        with Pool(processes) as pool:
            for parameters in self.config.configs:
                run_number += 1
                jobs.append(
                    pool.apply_async(
                        run_experiment,
                        args=(
                            parameters,
                            results,
                            self.verification_paths,
                            run_number,
                        ),
                        kwds={"config_name": parameters["config_name"]},
                    )
                )
            for job in jobs:
                job.get()

    def run(self):
        ga_instance = pygad.GA(
            num_generations=self.ga_parameters["num_generations"],
            num_parents_mating=self.ga_parameters["num_parents_mating"],
            fitness_func=self.score_parameters,
            sol_per_pop=self.ga_parameters["sol_per_pop"],
            num_genes=self.num_genes,
            gene_space=self.gene_space,
            gene_type=self.gene_type,
            parent_selection_type=self.parent_selection_type,
            crossover_type=self.crossover_type,
            mutation_type=self.mutation_type,
            mutation_num_genes=self.mutation_num_genes,
            parallel_processing=["process", MAX_WORKERS],
            on_generation=self.on_generation,
        )

        print("Genetic algorithm is running")
        ga_instance.run()

        matplotlib_use("Agg")
        ga_instance.plot_fitness(
            save_dir=f"{self.run_paths.experiment_dir}/fitness_graph.png"
        )
        print("The genetic algorithm is finished! Look at the graph.")

        ga_instance.save(f"./{self.run_paths.experiment_dir}/pygad_GA")

        print("5 best solutions are verifying with other random seeds. Please wait")
        self.check_best_solutions()
        save_best_solution(self.verification_paths.experiment_dir)

        print("The process is finished! Check the found config")


def save_best_solution(experiment_dir):
    stats = pandas.read_csv(f"{experiment_dir}/stats.csv").to_dict()
    scores = stats["mean_score (last 100 games)"]

    run_scores = {}
    for row_number, run_name in stats["name"].items():
        run_name = run_name.split("_", 2)[2]
        if run_name not in run_scores:
            run_scores[run_name] = [scores[row_number]]
        else:
            run_scores[run_name].append(scores[row_number])

    average_mean_scores = {}
    for run_name, mean_scores in run_scores.items():
        average_score = sum(mean_scores) / len(mean_scores)
        average_mean_scores[run_name] = average_score

    best_solution = max(average_mean_scores, key=average_mean_scores.get)
    best_average_mean_score = average_mean_scores[best_solution]

    for row_number, run_name in stats["name"].items():
        if run_name.split("_", 2)[2] == best_solution:
            best_config = {}
            for key, value in stats.items():
                if key in PARAMETER_NAMES and key != "seed":
                    best_config[key] = value[row_number]
            break

    config_file = tomlkit.document()
    config_file.add(
        tomlkit.comment(f"The average mean score is {best_average_mean_score}")
    )
    config_file.add(tomlkit.nl())
    for parameter, value in best_config.items():
        config_file.add(parameter, value)

    with open(
        f"{experiment_dir}/best_config.toml", mode="wt", encoding="utf-8"
    ) as file:
        tomlkit.dump(config_file, file)


def run_experiment(
    config, results, run_paths, run_number, generation=None, config_name=None
):

    randomizer = snake.set_seed(config)

    game = snake.SnakeGame(randomizer)
    renderer = None
    agent = snake.Agent(config, randomizer)
    matplotlib_use("Agg")
    plot = snake.Plot(enabled=False)

    snake.run(config, game, renderer, agent, plot)
    stats = [plot.max_score, plot.final_mean_score]

    if run_number is not None:
        run_paths.set_file_path_name(
            config["seed"],
            config_name=config_name,
            run_number=run_number,
            generation=generation,
        )

        plot.save(run_paths.file_path)

        results.add(stats, run_paths.file_name, config)

    return stats


def manual_main():
    jobs = []
    config = Config()
    config.build_sweep()
    processes = min(len(config.configs), MAX_WORKERS)
    run_paths = snake.RunPaths("manual_sweep")
    run_number = 0
    results = ResultsLog(run_paths.experiment_dir)

    with Pool(processes) as pool:
        for parameters in config.configs:
            run_number += 1
            jobs.append(
                pool.apply_async(
                    run_experiment,
                    args=(
                        parameters,
                        results,
                        run_paths,
                        run_number,
                    ),
                    kwds={"config_name": parameters["config_name"]},
                )
            )
        for job in jobs:
            job.get()

    save_best_solution(run_paths.experiment_dir)


def main():
    genetic_algorithm = GeneticAlgorithm()
    genetic_algorithm.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual-sweep", help="run manual sweep", action="store_true")
    parser.add_argument("--ga", help="run genetic algorithm", action="store_true")
    args = parser.parse_args()

    if args.manual_sweep or args.ga:
        start_time = time.time()

        if args.manual_sweep:
            manual_main()

        if args.ga:
            main()

        print("--- %s seconds ---" % (time.time() - start_time))

    else:
        parser.error("Choose --manual-sweep or --ga")
