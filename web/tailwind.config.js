/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    // Square design: no rounded corners anywhere.
    borderRadius: {
      none: "0",
      sm: "0",
      DEFAULT: "0",
      md: "0",
      lg: "0",
      xl: "0",
      "2xl": "0",
      "3xl": "0",
      full: "0",
    },
    extend: {
      colors: {
        // 60%: light workspace
        canvas: "#FAF9F7",
        card: "#FFFFFF",
        line: "#E4E4E7",
        // 30%: dark surfaces
        ink: "#18181B",
        raised: "#27272A",
        edge: "#3F3F46",
        // 10%: brand accent
        brand: "#FF751F",
        "brand-hover": "#E05E0B",
        "brand-text": "#C2410C", // small text on light (4.9:1); #E05E0B is large-text only
        "brand-tint": "#FFF3EB",
        "brand-line": "#FFD5BA",
        // clinical semantics, kept apart from the orange accent
        ok: "#15803D",
        warn: "#A16207",
        fail: "#B91C1C",
        info: "#1D4ED8",
        muted: "#52525B",
      },
      fontFamily: {
        sans: [
          '"Segoe UI Variable Text"',
          '"Segoe UI"',
          "system-ui",
          "-apple-system",
          "sans-serif",
        ],
        mono: ['"Cascadia Mono"', "ui-monospace", "monospace"],
      },
      boxShadow: {
        soft: "0 1px 2px rgba(24,24,27,0.05), 0 4px 14px rgba(24,24,27,0.04)",
      },
    },
  },
  plugins: [],
};
