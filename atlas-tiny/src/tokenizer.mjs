// This wrapper deliberately delegates tokenization to the unmodified birth implementation.
export {tokenize} from '../dist/atlas.js';
import {tokenize} from '../dist/atlas.js';
export function seedToken(text,vocab){
 return [...tokenize(text)].reverse().map(token=>vocab.indexOf(token)).find(id=>id>=3)??0;
}
