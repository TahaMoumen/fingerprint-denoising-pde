#!/usr/bin/env bash
# Télécharge et décompresse la base d'empreintes FVC2004 DB1_B.
# À lancer depuis la racine du projet :  bash data/telecharger.sh
set -e
cd "$(dirname "$0")"

name="fvc2004_DB1_B"
if [ -d "$name" ]; then echo "$name déjà présent"; exit 0; fi
echo "Téléchargement de $name ..."
wget -q --show-progress "http://bias.csr.unibo.it/fvc2004/Downloads/DB1_B.zip" -O "$name.zip"
mkdir -p "$name" && unzip -q "$name.zip" -d "$name" && rm "$name.zip"
echo "Terminé."