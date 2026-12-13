import { astToMathML, parseAst } from 'mathjax-typst/node';

// Compile our Typst expressions during the Astro build. Browsers only need MathML.
export function typst(source: string): string {
  const { root, errors } = parseAst(source, { mode: 'math' });
  if (errors?.length) throw new Error(`Invalid math in ${source} — ${JSON.stringify(errors)}`);
  return astToMathML(root, { unsupported: 'throw' });
}
