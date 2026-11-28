// Entry point for the Better Auth CLI only (`pnpm auth:schema`), which needs a
// module exporting a configured `auth`. The app builds its own via createAuth().
//
// After running it, review the schema diff: the CLI adds `@@map("user")` etc.,
// which would rename existing tables. Remove those lines before creating a migration.
import { PrismaClient } from "@prisma/client";

import { createAuth } from "./betterAuth.js";

export const auth = createAuth(new PrismaClient(), {
  baseURL: "http://localhost:4000",
  secret: "cli-only-not-a-real-secret-cli-only-not-a-real-secret",
  github: { clientId: "cli", clientSecret: "cli" },
});
