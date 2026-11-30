import { defineConfig } from "vite"
import { gui } from "@opencode/plugin/gui/vite"

// Builds the GUI part into one CommonJS file (dist/gui-experimental.cjs),
// which the ./gui-experimental export points at.
export default defineConfig({
  plugins: [gui({ entry: "gui/index.tsx", outFile: "dist/gui-experimental.cjs" })],
})
