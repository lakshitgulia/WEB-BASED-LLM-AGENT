import reactHooks from "eslint-plugin-react-hooks";
import react from "eslint-plugin-react";
import globals from "globals";

export default [
  { ignores: ["dist", ".stitch-reference"] },
  {
    files: ["**/*.{js,jsx}"],
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: "module",
      globals: { ...globals.browser, ...globals.es2022 },
      parserOptions: { ecmaFeatures: { jsx: true } },
    },
    plugins: { react, "react-hooks": reactHooks },
    settings: { react: { version: "detect" } },
    rules: {
      ...react.configs.recommended.rules,
      ...reactHooks.configs.recommended.rules,
      "react/prop-types": "off", // no PropTypes in this codebase; plain JS components throughout
      "react/react-in-jsx-scope": "off", // React 18 automatic JSX runtime
    },
  },
  {
    files: ["vite.config.js", "tailwind.config.js", "postcss.config.js", "eslint.config.js"],
    languageOptions: { globals: globals.node },
  },
];
