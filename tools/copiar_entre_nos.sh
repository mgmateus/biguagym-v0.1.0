#!/usr/bin/env bash
# Copia a instalação dos treinos HydroneGoto (venv, biguasim 1.1.0, mundo SkyDive 1.1.0 e o repositório) do nó que já a
# tem (cluster2) para outro nó do cluster, mantendo os caminhos (o venv do conda e o `pip -e` guardam caminhos absolutos
# de /home/users/teteu). Desde 2026-12 o cluster usa Slurm e o ssh do login aos nós não funciona: a cópia vai por
# `srun ... tar` no nó de login. Os homes dos nós são discos locais (não compartilhados).
#
# Uso (no nó de login 2titancluster):
#   DESTINO=cluster1 nohup bash copiar_entre_nos.sh > ~/copia_cluster1.log 2>&1 < /dev/null &
#   DESTINO=local    nohup bash copiar_entre_nos.sh > ~/copia_titan.log 2>&1 < /dev/null &   # para o próprio login
set -uo pipefail

ORIGEM=${ORIGEM:-cluster2}
PART_ORIGEM=${PART_ORIGEM:-v100}
DESTINO=${DESTINO:?defina DESTINO (nome do nó ou "local")}
PART_DESTINO=${PART_DESTINO:-v100}
ITENS=${ITENS:-"venv-biguagym biguasim biguagym-v0.1.0 .local/share/biguasim/1.1.0"}
EXCLUIR=(--exclude=biguagym-v0.1.0/treinos/cluster/piloto_goto --exclude=biguagym-v0.1.0/smoke_results
         --exclude=.local/share/biguasim/1.1.0/worlds/SkyDive/Linux/Biguasim/Saved)

origem() { srun -p "$PART_ORIGEM" -w "$ORIGEM" -c 1 --time=240 "$@"; }
destino() {
    if [ "$DESTINO" = local ]; then "$@"; else srun -p "$PART_DESTINO" -w "$DESTINO" -c 1 --time=240 "$@"; fi
}

echo "$(date +%F_%T) $ORIGEM -> $DESTINO: $ITENS"
echo "== tamanho na origem"; origem bash -c "cd \$HOME && du -sch $ITENS"
echo "== destino antes";    destino bash -c "hostname; df -h \$HOME | tail -1; cd \$HOME && ls -d $ITENS 2>&1"
for it in $ITENS; do
    if destino test -e "$HOME/$it"; then echo "$(date +%T) $it já existe no destino: pulado"; continue; fi
    echo "$(date +%T) copiando $it"
    origem tar -C "$HOME" "${EXCLUIR[@]}" -cf - "$it" | destino tar -C "$HOME" -xf -
    echo "$(date +%T) $it: rc ${PIPESTATUS[*]}"
done
echo "== destino depois"; destino bash -c "df -h \$HOME | tail -1; cd \$HOME && du -sch $ITENS"
echo "== conferência do mundo pelo manifesto"
destino bash -c "cd \$HOME/.local/share/biguasim/1.1.0/worlds/SkyDive && while read -r t f; do s=\$(stat -c %s \"\$f\" 2>/dev/null || echo X); [ \"\$s\" = \"\$t\" ] || echo \"DIFERE \$f\"; done < \$HOME/biguagym-v0.1.0/setup/skydive_manifest_1.1.0.txt | head; echo manifesto_conferido"
echo "== python"; destino bash -c "\$HOME/venv-biguagym/bin/python -c 'import torch, biguasim, gymnasium; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count()); import sys; sys.path.insert(0, \"\$HOME/biguagym-v0.1.0\"); import biguagym; print(len([e for e in gymnasium.registry if \"Hydrone\" in e or \"Bigua\" in e]))'"
echo "$(date +%F_%T) FIM_COPIA"
