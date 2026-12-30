import sys
from pathlib import Path
print("sys.path:", sys.path)
from construction.configuration import lire_configuration

config = lire_configuration(Path("configuration.toml"))
print("Config parametres:", config["parametres"])
