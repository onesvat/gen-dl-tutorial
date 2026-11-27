<script setup lang="ts">
// DiT block (adaLN-Zero) structure — static vector diagram.
import { t } from '../lib/i18n'
</script>

<template>
  <svg viewBox="0 0 516 445" class="dit-svg w-full h-auto block" role="img" :aria-label="t('DiT bloğu (adaLN-Zero) veri akışı', 'DiT block (adaLN-Zero) data flow')">
    <defs>
      <marker id="arr-ink" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#161B2E" />
      </marker>
      <marker id="arr-noise" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#B4531A" />
      </marker>
      <marker id="arr-data" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2556C4" />
      </marker>
    </defs>

    <!-- Outer frame -->
    <rect x="190" y="46" width="320" height="346" rx="14" fill="#FFFDF8" stroke="#E2DDD0" stroke-width="1.5" stroke-dasharray="5 4" />
    <text x="202" y="66" class="lbl-muted">{{ t('DiT bloğu (× L)', 'DiT block (× L)') }}</text>

    <!-- Left: conditioning branch -->
    <rect x="4" y="336" width="160" height="40" rx="9" fill="#E6ECFA" stroke="#2556C4" stroke-width="1.5" />
    <text x="84" y="361" text-anchor="middle" class="lbl-mono-data">c = emb(t)+emb(y)</text>

    <line x1="84" y1="336" x2="84" y2="270" stroke="#2556C4" stroke-width="1.7" marker-end="url(#arr-data)" />

    <rect x="4" y="204" width="160" height="64" rx="9" fill="#161B2E" />
    <text x="84" y="232" text-anchor="middle" class="lbl-net">{{ t('Koşul MLP', 'Condition MLP') }}</text>
    <text x="84" y="252" text-anchor="middle" class="lbl-net-sub">{{ t('son katman = 0', 'last layer = 0') }}</text>

    <!-- Fan-out of the 6 modulation parameters -->
    <line x1="164" y1="236" x2="178" y2="236" stroke="#B4531A" stroke-width="1.7" />
    <line x1="178" y1="106" x2="178" y2="346" stroke="#B4531A" stroke-width="1.7" />

    <!-- γ1, β1 -->
    <line x1="178" y1="346" x2="242" y2="346" stroke="#B4531A" stroke-width="1.6" marker-end="url(#arr-noise)" />
    <text x="210" y="339" text-anchor="middle" class="lbl-noise">γ₁, β₁</text>

    <!-- α1 -->
    <line x1="178" y1="266" x2="242" y2="266" stroke="#B4531A" stroke-width="1.6" marker-end="url(#arr-noise)" />
    <text x="210" y="259" text-anchor="middle" class="lbl-noise">α₁</text>

    <!-- γ2, β2 -->
    <line x1="178" y1="188" x2="242" y2="188" stroke="#B4531A" stroke-width="1.6" marker-end="url(#arr-noise)" />
    <text x="210" y="181" text-anchor="middle" class="lbl-noise">γ₂, β₂</text>

    <!-- α2 -->
    <line x1="178" y1="106" x2="242" y2="106" stroke="#B4531A" stroke-width="1.6" marker-end="url(#arr-noise)" />
    <text x="210" y="99" text-anchor="middle" class="lbl-noise">α₂</text>

    <!-- Right: main token stream (bottom to top, two symmetric sub-blocks) -->
    <!-- Input h -->
    <rect x="280" y="404" width="144" height="34" rx="9" fill="#E6ECFA" stroke="#2556C4" stroke-width="1.5" />
    <text x="352" y="426" text-anchor="middle" class="lbl-mono-data">{{ t('h (tokenlar)', 'h (tokens)') }}</text>
    <line x1="352" y1="404" x2="352" y2="366" stroke="#161B2E" stroke-width="1.8" marker-end="url(#arr-ink)" />

    <!-- Residual 1 bypass -->
    <circle cx="352" cy="380" r="3.2" fill="#161B2E" />
    <path d="M 352 380 L 486 380 L 486 232 L 368 232" fill="none" stroke="#161B2E" stroke-width="1.6" marker-end="url(#arr-ink)" />

    <!-- Sub-block 1: adaLN → Self-Attention → Gate → + -->
    <rect x="244" y="330" width="216" height="33" rx="8" fill="#FBEEE3" stroke="#C9621F" stroke-width="1.4" />
    <text x="352" y="351" text-anchor="middle" class="lbl-mono-noise">(1 + γ₁) ⊙ LN(h) + β₁</text>
    <line x1="352" y1="330" x2="352" y2="319" stroke="#161B2E" stroke-width="1.6" marker-end="url(#arr-ink)" />

    <rect x="244" y="284" width="216" height="33" rx="8" fill="#161B2E" />
    <text x="352" y="305" text-anchor="middle" class="lbl-net">Multi-Head Self-Attention</text>
    <line x1="352" y1="284" x2="352" y2="279" stroke="#161B2E" stroke-width="1.6" />

    <rect x="244" y="252" width="216" height="27" rx="8" fill="#FBEEE3" stroke="#C9621F" stroke-width="1.4" />
    <text x="352" y="270" text-anchor="middle" class="lbl-mono-noise">× α₁  ({{ t('kapı', 'gate') }})</text>
    <line x1="352" y1="252" x2="352" y2="244" stroke="#161B2E" stroke-width="1.6" />

    <circle cx="352" cy="232" r="12" fill="#FFFDF8" stroke="#161B2E" stroke-width="1.7" />
    <text x="352" y="238" text-anchor="middle" class="lbl-plus">+</text>
    <line x1="352" y1="220" x2="352" y2="206" stroke="#161B2E" stroke-width="1.7" marker-end="url(#arr-ink)" />

    <!-- Residual 2 bypass -->
    <circle cx="352" cy="213" r="3.2" fill="#161B2E" />
    <path d="M 352 213 L 486 213 L 486 73 L 368 73" fill="none" stroke="#161B2E" stroke-width="1.6" marker-end="url(#arr-ink)" />

    <!-- Sub-block 2: adaLN → MLP → Gate → + -->
    <rect x="244" y="172" width="216" height="33" rx="8" fill="#FBEEE3" stroke="#C9621F" stroke-width="1.4" />
    <text x="352" y="193" text-anchor="middle" class="lbl-mono-noise">(1 + γ₂) ⊙ LN(h) + β₂</text>
    <line x1="352" y1="172" x2="352" y2="161" stroke="#161B2E" stroke-width="1.6" marker-end="url(#arr-ink)" />

    <rect x="244" y="126" width="216" height="33" rx="8" fill="#161B2E" />
    <text x="352" y="147" text-anchor="middle" class="lbl-net">MLP ({{ t('noktasal', 'pointwise') }})</text>
    <line x1="352" y1="126" x2="352" y2="121" stroke="#161B2E" stroke-width="1.6" />

    <rect x="244" y="94" width="216" height="27" rx="8" fill="#FBEEE3" stroke="#C9621F" stroke-width="1.4" />
    <text x="352" y="112" text-anchor="middle" class="lbl-mono-noise">× α₂  ({{ t('kapı', 'gate') }})</text>
    <line x1="352" y1="94" x2="352" y2="85" stroke="#161B2E" stroke-width="1.6" />

    <circle cx="352" cy="73" r="12" fill="#FFFDF8" stroke="#161B2E" stroke-width="1.7" />
    <text x="352" y="79" text-anchor="middle" class="lbl-plus">+</text>

    <!-- Output h_out -->
    <line x1="352" y1="61" x2="352" y2="40" stroke="#161B2E" stroke-width="1.8" marker-end="url(#arr-ink)" />
    <rect x="280" y="6" width="144" height="32" rx="9" fill="#E6ECFA" stroke="#2556C4" stroke-width="1.5" />
    <text x="352" y="27" text-anchor="middle" class="lbl-mono-data">h_out</text>
  </svg>
</template>

<style scoped>
.dit-svg text { font-family: var(--f-body); }
.lbl-muted { font-size: 12.5px; fill: #4A5064; font-weight: 600; }
.lbl-mono-data { font-family: var(--f-mono); font-size: 13px; fill: #2556C4; font-weight: 600; }
.lbl-mono-noise { font-family: var(--f-mono); font-size: 12.5px; fill: #B4531A; font-weight: 600; }
.lbl-noise { font-family: var(--f-mono); font-size: 12.5px; fill: #B4531A; font-weight: 600; }
.lbl-net { font-family: var(--f-display); font-size: 13.5px; fill: #F3F1EA; font-weight: 600; }
.lbl-net-sub { font-size: 12px; fill: #F2A65A; font-weight: 600; }
.lbl-plus { font-size: 16px; fill: #161B2E; font-weight: 700; }
</style>
