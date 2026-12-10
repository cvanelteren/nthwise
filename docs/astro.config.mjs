import { defineConfig } from 'astro/config';

const rtdUrl = process.env.READTHEDOCS_CANONICAL_URL;
const site = rtdUrl ? new URL(rtdUrl).origin : 'https://cvanelteren.github.io';
const base = rtdUrl ? new URL(rtdUrl).pathname : '/nthwise';

export default defineConfig({
  site,
  base,
  output: 'static',
  markdown: {
    shikiConfig: {
      themes: {
        light: 'github-light',
        dark: 'github-dark',
      },
    },
  },
});
