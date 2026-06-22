# MySQL 锁机制详解

## 行锁实现

Record Lock 锁索引记录。Gap Lock 锁间隙防止插入。Next-Key Lock = Record Lock + Gap Lock。RR 隔离级别默认。

## 死锁检测

innodb_deadlock_detect 自动检测。回滚事务量最小的事务。高并发时死锁检测消耗 CPU，可禁用+调事务超时。

## MVCC

Read View 决定可见性。undo log 保留旧版本数据。RC 级别每条语句新 Read View，RR 只开一次。
