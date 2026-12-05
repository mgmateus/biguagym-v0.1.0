#!/usr/bin/env bash
# Diagnóstico rápido do simulador num nó novo: roda o binário do mundo SkyDive 1.1.0 direto por alguns segundos e mostra
# a saída e o log do Unreal. Uso (pelo login): srun -p titan -w 2titancluster -c 2 --gres=gpu:2 --time=5 bash tools/diag_sim.sh
W=$HOME/.local/share/biguasim/1.1.0/worlds/SkyDive
echo "== $(hostname) $(date +%T)"
ls -la "$W/Linux" | head; B=$(find "$W/Linux" -path '*Binaries/Linux/*' -type f -perm -u+x | head -3); echo "binários: $B"
B=$W/Linux/Biguasim/Binaries/Linux/Holodeck
echo "== saída do smoke"; grep -v '^ *$' "$HOME/biguagym-v0.1.0/smoke_results/titan/saida_HydroneGotoPilares-v1.log" | grep -vi warn | tail -6 | cut -c1-200
echo "== ldd (faltando)"; ldd "$B" 2>&1 | grep -i 'not found' | head
echo "== vulkan"; ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>&1; /sbin/ldconfig -p | grep -i -E 'libvulkan|libGLX_nvidia' | head -3
echo "== rodando $B por ${SEG:-25} s"
timeout -k 5 "${SEG:-25}" "$B" ${ARGS:--RenderOffscreen -nosound} 2>&1 | grep -v '^\s*$' | tail -15 | cut -c1-200
L=$(ls -t "$W"/Linux/*/Saved/Logs/*.log 2>/dev/null | head -1); echo "== log $L"
[ -n "$L" ] && grep -i -E 'error|fail|vulkan|fatal|signal|rhi' "$L" | head -20 | cut -c1-200
echo FIM_DIAG
