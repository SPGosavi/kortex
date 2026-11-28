import type { PrismaClient } from "@prisma/client";

import { notFound } from "./errors.js";

// Every lookup is scoped by the caller's userId: someone else's id is a 404,
// indistinguishable from a missing one.

export async function ownedProject(db: PrismaClient, userId: string, id: string) {
  return (await db.project.findFirst({ where: { id, userId } })) ?? Promise.reject(notFound("Project"));
}

export async function ownedDataSource(db: PrismaClient, userId: string, id: string) {
  return (
    (await db.dataSource.findFirst({ where: { id, project: { userId } } })) ??
    Promise.reject(notFound("Data source"))
  );
}

export async function ownedRun(db: PrismaClient, userId: string, id: string) {
  return (
    (await db.trainingRun.findFirst({ where: { id, project: { userId } } })) ??
    Promise.reject(notFound("Run"))
  );
}
