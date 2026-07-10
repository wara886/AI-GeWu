# Go channel close and context cancellation

## Closed channel receive returns zero value and ok=false

In Go, receiving from a closed channel succeeds immediately. If buffered values remain, receives return those values first. After the buffer is drained, a receive returns the zero value of the channel element type.

Use the comma-ok form to detect closure:

```go
v, ok := <-ch
if !ok {
    // ch is closed and no more values remain
}
```

The `ok` value is false when the channel is closed and drained.

## Goroutines listen on ctx.Done for cancellation

Go goroutines usually listen for context cancellation by selecting on `ctx.Done()`. The `Done` channel is closed when the context is cancelled or times out.

```go
select {
case <-ctx.Done():
    return ctx.Err()
case item := <-work:
    _ = item
}
```

This pattern lets a goroutine stop work when the caller cancels the context.
