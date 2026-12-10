import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://cvanelteren.github.io',
  base: '/nthwise',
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
