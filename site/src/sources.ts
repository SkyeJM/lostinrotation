// The works this project builds on, as the build spec lists them (Appendix B). Links only: no figure from
// any of them is quoted here.

export interface Work {
  name: string;
  url: string;
  note: string;
}

export const METHOD_SOURCES: Work[] = [
  { name: "Plato's Key", url: "https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key", note: "the rotation-plus-scale map, the layer-selection warning and the controls" },
  { name: "TransLatent", url: "https://arxiv.org/abs/2612.09098", note: "the pairing rule, the recovery protocol, the token-identity baseline and the start-token notes" },
  { name: "TransLatent repository", url: "https://github.com/poloclub/TransLatent", note: "the pairing function ported here, MIT-licensed" },
  { name: "iKey", url: "https://github.com/kunwuz/ikey", note: "unpaired alignment, the trust score and the agent relay" },
  { name: "neuralese-swarms", url: "https://github.com/Ayan-Bandyopadhyay/neuralese-swarms", note: "latent agent messages and their reported weak spots" },
  { name: "Plato's Imprint", url: "https://divergentlabs.xyz/blog/platos-imprint", note: "the start-token collapse and the effect of receiver size" },
];

export const FRAMING_SOURCES: Work[] = [
  { name: "Debates of the Platonic Representation Hypothesis", url: "https://github.com/sophicle/prh-debates", note: "the structure hierarchy, calibration, input richness and senses of similarity" },
  { name: "Local Orthogonal Atlases", url: "https://arxiv.org/abs/2612.09518", note: "local against global rotations in vision and 3D encoders" },
  { name: "Thinking in Different Spaces", url: "https://arxiv.org/abs/2603.20406", note: "the domain-specific claim that the toy test re-examines" },
  { name: "A negative result on cross-model activation transfer", url: "https://arxiv.org/pdf/2606.03280", note: "norm mismatch, and fit quality against usability" },
  { name: "Master Key", url: "https://arxiv.org/pdf/2604.06377", note: "bears on the residual line" },
  { name: "Platonic Reasoning", url: "https://arxiv.org/pdf/2611.41696", note: "bears on the residual line" },
  { name: "RePR", url: "https://alanbaade.github.io/repr/", note: "bears on the residual line" },
];
