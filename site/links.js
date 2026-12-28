'use strict';
// Every address outside this site, in one place. An empty one hides its buttons, so no link on the site goes nowhere.
// The token's three lines can also be changed from /admin, when the site runs with functions/_middleware.js.
const LINKS = {
  github: '',      // https://github.com/OWNER/REPO
  x: '',           // https://x.com/NAME
  telegram: '',    // https://t.me/NAME
  token: '',       // the contract on Ink, once it exists
  ticker: 'OWLORE',
  treasury: [],    // wallets that buy the token back: what they buy is shown as a buyback
  explorer: 'https://explorer.inkonchain.com',
  rpc: 'https://ink-rpc.publicnode.com',
};
